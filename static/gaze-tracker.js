/**
 * gaze-tracker.js
 *
 * A standalone wrapper around WebGazer.js for webcam-based eye tracking.
 * Loaded via a plain <script> tag; exposes a global `GazeTracker` object.
 *
 * Event shape matches the existing mouse-tracking format used by the Flask app:
 *   { x: number, y: number, timestamp: number }
 *
 * Fixations are detected with a simple I-DT (dispersion-threshold) algorithm:
 * consecutive gaze points within 30 px for at least 100 ms are grouped together.
 */

(function () {
  "use strict";

  // ---------------------------------------------------------------------------
  // Configuration
  // ---------------------------------------------------------------------------

  /** CDN URL for the WebGazer library (loaded dynamically by init()). */
  // Pin the version so a CDN update cannot change the tracker implementation
  // underneath the application.
  var WEBGAZER_CDN =
    "https://cdn.jsdelivr.net/npm/webgazer@3.5.3/dist/webgazer.js";

  /**
   * WebGazer's FaceMesh runtime is loaded separately from webgazer.js.  Its
   * default is a relative "./mediapipe/face_mesh" URL, which resolves against
   * this Flask app and 404s after the user grants camera permission.  Keep the
   * runtime on the same pinned CDN version as the main library.
   */
  var FACEMESH_SOLUTION_PATH =
    "https://cdn.jsdelivr.net/npm/webgazer@3.5.3/dist/mediapipe/face_mesh";

  /** Max distance (px) between points still considered part of one fixation. */
  var FIXATION_RADIUS_PX = 90; // Tuned based on ~56 px baseline stddev

  /** Minimum duration (ms) before a cluster counts as a fixation. */
  var FIXATION_MIN_DURATION_MS = 100;

  /** Number of clicks required on each calibration dot. */
  var CLICKS_PER_DOT = 3;

  /** 3×3 grid: row/column fractions (0–1) for dot placement on screen. */
  var GRID_FRACTIONS = [0.15, 0.5, 0.85];

  // ---------------------------------------------------------------------------
  // Internal state
  // ---------------------------------------------------------------------------

  var initialized = false;
  var recording = false;

  /** Raw gaze samples collected while recording is active. */
  var gazeData = [];

  /** Completed fixation events derived from gazeData in real time. */
  var fixations = [];

  /** Active fixation cluster being built (null when between fixations). */
  var activeCluster = null;

  /** Whether a face was detected on the last gaze callback (null = unknown). */
  var faceVisible = null;

  var faceLostCallbacks = [];
  var faceFoundCallbacks = [];

  /** Reference to the calibration overlay DOM node (null when not calibrating). */
  var calibrationOverlay = null;

  // ---------------------------------------------------------------------------
  // Utility helpers
  // ---------------------------------------------------------------------------

  /**
   * Euclidean distance between two {x, y} points.
   */
  function distance(a, b) {
    var dx = a.x - b.x;
    var dy = a.y - b.y;
    return Math.sqrt(dx * dx + dy * dy);
  }

  /**
   * Centroid (average x/y) of an array of gaze points.
   */
  function centroid(points) {
    var sumX = 0;
    var sumY = 0;
    for (var i = 0; i < points.length; i++) {
      sumX += points[i].x;
      sumY += points[i].y;
    }
    return { x: sumX / points.length, y: sumY / points.length };
  }

  /**
   * Dynamically inject a <script> tag and return a Promise that resolves
   * when the script has loaded (or rejects on network error).
   */
  function loadScript(src) {
    return new Promise(function (resolve, reject) {
      // Re-use an already-loaded script tag if present.
      var existing = document.querySelector('script[src="' + src + '"]');
      if (existing) {
        if (existing.getAttribute("data-loaded") === "true") {
          resolve();
          return;
        }
        existing.addEventListener("load", function () {
          resolve();
        });
        existing.addEventListener("error", function () {
          reject(new Error("Failed to load script: " + src));
        });
        return;
      }

      var script = document.createElement("script");
      script.src = src;
      script.async = true;
      script.onload = function () {
        script.setAttribute("data-loaded", "true");
        resolve();
      };
      script.onerror = function () {
        reject(new Error("Failed to load script: " + src));
      };
      document.head.appendChild(script);
    });
  }

  /**
   * Fire face-status callbacks only when the state actually changes
   * (avoids spamming onFaceLost on every null gaze sample).
   */
  function updateFaceStatus(isVisible) {
    if (faceVisible === isVisible) {
      return;
    }
    faceVisible = isVisible;

    var callbacks = isVisible ? faceFoundCallbacks : faceLostCallbacks;
    for (var i = 0; i < callbacks.length; i++) {
      callbacks[i]();
    }
  }

  // ---------------------------------------------------------------------------
  // Fixation detection (I-DT algorithm)
  // ---------------------------------------------------------------------------

  /**
   * Finalize the current cluster as a fixation if it meets the duration
   * threshold, then reset the cluster.
   */
  function closeActiveCluster() {
    if (!activeCluster || activeCluster.points.length === 0) {
      activeCluster = null;
      return;
    }

    var startTime = activeCluster.points[0].timestamp;
    var endTime =
      activeCluster.points[activeCluster.points.length - 1].timestamp;
    var duration = endTime - startTime;

    if (duration >= FIXATION_MIN_DURATION_MS) {
      var center = centroid(activeCluster.points);
      fixations.push({
        x: center.x,
        y: center.y,
        startTime: startTime,
        duration: duration,
      });
    }

    activeCluster = null;
  }

  /**
   * Feed one gaze sample into the fixation detector while recording.
   */
  function processFixation(point) {
    if (!activeCluster) {
      activeCluster = { points: [point] };
      return;
    }

    var center = centroid(activeCluster.points);

    if (distance(point, center) <= FIXATION_RADIUS_PX) {
      activeCluster.points.push(point);
      return;
    }

    // Point moved outside the radius — close the old cluster, start a new one.
    closeActiveCluster();
    activeCluster = { points: [point] };
  }

  // ---------------------------------------------------------------------------
  // WebGazer gaze callback (runs continuously after init)
  // ---------------------------------------------------------------------------

  /**
   * Called by WebGazer on every prediction frame (~30–60 ms apart).
   * Handles face detection and, when recording, stores gaze samples.
   */
  function onGazePrediction(data /*, elapsedTime */) {
    // WebGazer passes null when it cannot detect a face / make a prediction.
    if (!data || typeof data.x !== "number" || typeof data.y !== "number") {
      updateFaceStatus(false);
      return;
    }

    updateFaceStatus(true);

    // WebGazer predictions can land a few pixels outside the viewport.
    // Clamp them at the boundary so all downstream consumers receive safe
    // screen coordinates.
    var clampedX = Math.max(0, Math.min(data.x, window.innerWidth));
    var clampedY = Math.max(0, Math.min(data.y, window.innerHeight));

    if (!recording) {
      return;
    }

    var sample = {
      x: clampedX,
      y: clampedY,
      timestamp: Date.now(),
    };

    gazeData.push(sample);
    processFixation(sample);
  }

  // ---------------------------------------------------------------------------
  // Calibration overlay
  // ---------------------------------------------------------------------------

  /**
   * Build and display the full-screen 9-point calibration UI.
   * Each dot must be clicked CLICKS_PER_DOT times; WebGazer receives the
   * known screen position via recordScreenPosition() to learn the mapping.
   */
  function showCalibrationOverlay(onComplete) {
    if (calibrationOverlay) {
      return;
    }

    var overlay = document.createElement("div");
    overlay.id = "gaze-calibration-overlay";
    overlay.style.cssText = [
      "position: fixed",
      "inset: 0",
      "z-index: 10000",
      "background: rgba(0, 0, 0, 0.85)",
      "display: flex",
      "flex-direction: column",
      "align-items: center",
      "justify-content: center",
      "font-family: system-ui, sans-serif",
      "color: #fff",
    ].join(";");

    var instructions = document.createElement("p");
    instructions.textContent =
      "Look at each dot and click it " +
      CLICKS_PER_DOT +
      " times. Progress is shown on each dot.";
    instructions.style.cssText =
      "margin: 0 0 24px; max-width: 420px; text-align: center; line-height: 1.5";
    overlay.appendChild(instructions);

    var grid = document.createElement("div");
    grid.style.cssText =
      "position: relative; width: 100vw; height: 70vh; max-height: 600px";

    /** @type {Array<{el: HTMLElement, clicks: number, centerX: number, centerY: number}>} */
    var dots = [];
    var completedDots = 0;

    function checkAllComplete() {
      if (completedDots < 9) {
        return;
      }
      removeCalibrationOverlay();
      if (typeof onComplete === "function") {
        onComplete();
      }
    }

    function markDotComplete(dot) {
      dot.el.style.background = "#4caf50";
      dot.el.style.borderColor = "#81c784";
      dot.el.textContent = "✓";
      dot.el.style.cursor = "default";
      dot.el.style.pointerEvents = "none";
      completedDots++;
      checkAllComplete();
    }

    // Create 9 dots in a 3×3 grid.
    for (var row = 0; row < 3; row++) {
      for (var col = 0; col < 3; col++) {
        (function (rowIdx, colIdx) {
          var dot = document.createElement("button");
          dot.type = "button";
          dot.setAttribute("aria-label", "Calibration point");
          dot.style.cssText = [
            "position: absolute",
            "width: 48px",
            "height: 48px",
            "margin: -24px 0 0 -24px",
            "border-radius: 50%",
            "border: 3px solid #fff",
            "background: #2196f3",
            "color: #fff",
            "font-size: 14px",
            "font-weight: bold",
            "cursor: pointer",
            "padding: 0",
            "left: " + GRID_FRACTIONS[colIdx] * 100 + "%",
            "top: " + GRID_FRACTIONS[rowIdx] * 100 + "%",
            "transition: background 0.2s, transform 0.1s",
          ].join(";");

          var dotState = {
            el: dot,
            clicks: 0,
            centerX: 0,
            centerY: 0,
          };

          dot.textContent = "0/" + CLICKS_PER_DOT;

          dot.addEventListener("click", function () {
            if (dotState.clicks >= CLICKS_PER_DOT) {
              return;
            }

            // Measure the dot's center in viewport coordinates — this is the
            // ground-truth position we tell WebGazer about.
            var rect = dot.getBoundingClientRect();
            dotState.centerX = rect.left + rect.width / 2;
            dotState.centerY = rect.top + rect.height / 2;

            if (window.webgazer && window.webgazer.recordScreenPosition) {
              window.webgazer.recordScreenPosition(
                dotState.centerX,
                dotState.centerY,
                "click"
              );
            }

            dotState.clicks++;
            dot.textContent = dotState.clicks + "/" + CLICKS_PER_DOT;

            if (dotState.clicks >= CLICKS_PER_DOT) {
              markDotComplete(dotState);
            }
          });

          dots.push(dotState);
          grid.appendChild(dot);
        })(row, col);
      }
    }

    overlay.appendChild(grid);
    document.body.appendChild(overlay);
    calibrationOverlay = overlay;
  }

  function removeCalibrationOverlay() {
    if (calibrationOverlay && calibrationOverlay.parentNode) {
      calibrationOverlay.parentNode.removeChild(calibrationOverlay);
    }
    calibrationOverlay = null;
  }

  // ---------------------------------------------------------------------------
  // Public API — attached to window.GazeTracker
  // ---------------------------------------------------------------------------

  var GazeTracker = {
    /**
     * Load WebGazer from the CDN, request webcam permission, and wire up the
     * gaze listener. Must be called once before calibrate() or start().
     *
     * Returns a Promise that resolves when the camera is active.
     */
    init: function () {
      if (initialized) {
        return Promise.resolve();
      }

      return loadScript(WEBGAZER_CDN).then(function () {
        if (!window.webgazer) {
          throw new Error(
            "WebGazer failed to load — window.webgazer is undefined."
          );
        }

        // Configure WebGazer: hide its default UI, start fresh each session.
        // Keep these calls separate so a minified third-party-library failure
        // reports the configuration stage that caused it.
        try {
          window.webgazer.setRegression("ridge");
          window.webgazer.setTracker("TFFacemesh");
          window.webgazer.params.faceMeshSolutionPath = FACEMESH_SOLUTION_PATH;
          window.webgazer.saveDataAcrossSessions(false);
          window.webgazer.showVideo(false);
          window.webgazer.showPredictionPoints(false);

          // Register before begin() so the prediction loop is fully configured
          // as soon as the FaceMesh model and camera are ready.
          window.webgazer.setGazeListener(onGazePrediction);
        } catch (error) {
          console.error("WebGazer configuration error:", error);
          throw new Error(
            "WebGazer configuration failed: " +
              (error && error.message ? error.message : String(error))
          );
        }

        // begin() activates the webcam and starts the prediction loop.
        // Promise.resolve also supports older builds whose begin() is sync.
        var startup;
        try {
          startup = window.webgazer.begin();
        } catch (error) {
          console.error("WebGazer synchronous startup error:", error);
          throw new Error(
            "WebGazer startup failed: " +
              (error && error.message ? error.message : String(error))
          );
        }

        return Promise.resolve(startup)
          .then(function () {
            // begin() registers global click/move listeners for auto-calibration.
            // We do our own 9-point UI, so disable those to avoid stray clicks
            // polluting the regression model.
            window.webgazer.removeMouseEventListeners();

            initialized = true;
          })
          .catch(function (error) {
            console.error("WebGazer asynchronous startup error:", error);
            throw new Error(
              "WebGazer startup failed: " +
                (error && error.message ? error.message : String(error))
            );
          });
      });
    },

    /**
     * Show the 9-point calibration overlay. The user clicks each dot
     * CLICKS_PER_DOT times while looking at it. Calls onComplete when finished.
     */
    calibrate: function (onComplete) {
      if (!initialized) {
        console.error("GazeTracker.calibrate(): call init() first.");
        return;
      }
      showCalibrationOverlay(onComplete);
    },

    /**
     * Begin recording gaze samples and detecting fixations.
     * Clears any data from a previous session.
     */
    start: function () {
      if (!initialized) {
        console.error("GazeTracker.start(): call init() first.");
        return;
      }

      gazeData = [];
      fixations = [];
      activeCluster = null;
      recording = true;
    },

    /**
     * Stop recording. Any in-progress fixation cluster is finalized first.
     */
    stop: function () {
      recording = false;
      closeActiveCluster();
    },

    /**
     * @returns {Array<{x: number, y: number, timestamp: number}>}
     *          A shallow copy of all recorded gaze samples.
     */
    getData: function () {
      return gazeData.slice();
    },

    /**
     * @returns {Array<{x: number, y: number, startTime: number, duration: number}>}
     *          A shallow copy of detected fixation events.
     */
    getFixations: function () {
      return fixations.slice();
    },

    /**
     * Register a callback fired when WebGazer loses face tracking.
     * Callback receives no arguments; register multiple if needed.
     */
    onFaceLost: function (callback) {
      if (typeof callback === "function") {
        faceLostCallbacks.push(callback);
      }
    },

    /**
     * Register a callback fired when WebGazer detects a face again
     * after it was lost.
     */
    onFaceFound: function (callback) {
      if (typeof callback === "function") {
        faceFoundCallbacks.push(callback);
      }
    },
  };

  // Expose globally so the module works with a plain <script> tag.
  window.GazeTracker = GazeTracker;
})();
