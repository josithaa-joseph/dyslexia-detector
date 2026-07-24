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
  // Reading metrics
  // ---------------------------------------------------------------------------

  /**
   * Return one rectangle for each visual line created by wrapped text.
   * Range.getClientRects() runs on each text node because a single text node
   * can be rendered as several fragments when its paragraph wraps.
   */
  function getVisualLines(readingTextElement) {
    var walker = document.createTreeWalker(
      readingTextElement,
      NodeFilter.SHOW_TEXT
    );
    var fragments = [];
    var textNode;

    while ((textNode = walker.nextNode())) {
      if (!textNode.nodeValue.trim()) {
        continue;
      }

      var range = document.createRange();
      range.selectNodeContents(textNode);
      var rects = range.getClientRects();
      for (var i = 0; i < rects.length; i++) {
        if (rects[i].width > 0 && rects[i].height > 0) {
          fragments.push({
            top: rects[i].top,
            bottom: rects[i].bottom,
            centerY: rects[i].top + rects[i].height / 2,
          });
        }
      }
    }

    fragments.sort(function (a, b) {
      return a.centerY - b.centerY;
    });

    var lines = [];
    for (var j = 0; j < fragments.length; j++) {
      var fragment = fragments[j];
      var lastLine = lines[lines.length - 1];

      // Inline children can create multiple rects on the same visual line.
      // Merge fragments whose vertical centers are effectively identical (within 4px).
      if (lastLine && Math.abs(fragment.centerY - lastLine.centerY) <= 4) {
        lastLine.top = Math.min(lastLine.top, fragment.top);
        lastLine.bottom = Math.max(lastLine.bottom, fragment.bottom);
        lastLine.centerY =
          lastLine.top + (lastLine.bottom - lastLine.top) / 2;
      } else {
        lines.push(fragment);
      }
    }

    return lines;
  }

  /**
   * Filter fixations to keep those that fall within an element's
   * bounding box, expanded by a vertical margin (default 80px) and
   * horizontal margin (default 50px).
   */
  function filterFixationsToElement(
    fixations,
    element,
    verticalMarginPx,
    horizontalMarginPx
  ) {
    if (!element || !Array.isArray(fixations)) {
      return Array.isArray(fixations) ? fixations : [];
    }

    var vMargin = typeof verticalMarginPx === "number" ? verticalMarginPx : 80;
    var hMargin = typeof horizontalMarginPx === "number" ? horizontalMarginPx : 50;

    var rect = element.getBoundingClientRect();
    var minX = rect.left - hMargin;
    var maxX = rect.right + hMargin;
    var minY = rect.top - vMargin;
    var maxY = rect.bottom + vMargin;

    return fixations.filter(function (fix) {
      return (
        typeof fix === "object" &&
        fix !== null &&
        typeof fix.x === "number" &&
        typeof fix.y === "number" &&
        fix.x >= minX &&
        fix.x <= maxX &&
        fix.y >= minY &&
        fix.y <= maxY
      );
    });
  }

  /**
   * Compute reading metrics from viewport-coordinate fixation events.
   */
  function computeReadingMetrics(fixations, readingTextElement) {
    var rawFixations = Array.isArray(fixations) ? fixations : [];
    var safeFixations = filterFixationsToElement(
      rawFixations,
      readingTextElement,
      80,
      50
    );
    var lines = getVisualLines(readingTextElement);
    var fixationCount = safeFixations.length;
    var regressionCount = 0;
    var durationTotal = 0;
    var velocityTotal = 0;
    var velocityCount = 0;
    var previousFixation = null;
    var previousLineIndex = -1;

    for (var i = 0; i < fixationCount; i++) {
      var fixation = safeFixations[i];
      durationTotal += fixation.duration;

      // Both Range rects and gaze samples are viewport-relative. Assign the
      // fixation to the line whose vertical center is closest to its y value.
      var nearestLineIndex = 0;
      var nearestDistance = Infinity;
      for (var lineIndex = 0; lineIndex < lines.length; lineIndex++) {
        var lineDistance = Math.abs(fixation.y - lines[lineIndex].centerY);
        if (lineDistance < nearestDistance) {
          nearestDistance = lineDistance;
          nearestLineIndex = lineIndex;
        }
      }

      if (previousFixation) {
        // A backward move on one line, or any move to an earlier visual line,
        // is counted as a reading regression.
        if (
          (nearestLineIndex === previousLineIndex &&
            fixation.x < previousFixation.x - 20) ||
          nearestLineIndex < previousLineIndex
        ) {
          regressionCount++;
        }

        var dx = fixation.x - previousFixation.x;
        var dy = fixation.y - previousFixation.y;
        var elapsedMs = fixation.startTime - previousFixation.startTime;
        if (elapsedMs > 0) {
          velocityTotal += Math.sqrt(dx * dx + dy * dy) / elapsedMs;
          velocityCount++;
        }
      }

      previousFixation = fixation;
      previousLineIndex = nearestLineIndex;
    }

    var readingSpanMs = 0;
    if (fixationCount > 0) {
      var first = safeFixations[0];
      var last = safeFixations[fixationCount - 1];
      readingSpanMs = last.startTime + last.duration - first.startTime;
    }

    return {
      fixationCount: fixationCount,
      regressionCount: regressionCount,
      regressionRatio: fixationCount ? regressionCount / fixationCount : 0,
      avgFixationDuration: fixationCount ? durationTotal / fixationCount : 0,
      fixationsPerSecond:
        readingSpanMs > 0 ? (fixationCount * 1000) / readingSpanMs : 0,
      saccadeVelocity: velocityCount ? velocityTotal / velocityCount : 0,
    };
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

      // Show video preview ONLY during calibration
      if (window.webgazer && typeof window.webgazer.showVideo === "function") {
        try {
          window.webgazer.showVideo(true);
        } catch (e) {
          console.warn("Error showing video during calibration:", e);
        }
      }

      showCalibrationOverlay(function () {
        // Automatically hide video preview once calibration finishes
        if (window.webgazer && typeof window.webgazer.showVideo === "function") {
          try {
            window.webgazer.showVideo(false);
          } catch (e) {
            console.warn("Error hiding video after calibration:", e);
          }
        }

        if (typeof onComplete === "function") {
          onComplete();
        }
      });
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

    computeReadingMetrics: computeReadingMetrics,
    filterFixationsToElement: filterFixationsToElement,

    /**
     * Clear any existing scanpath SVG overlay from containerElement.
     */
    clearScanpath: function (containerElement) {
      if (!containerElement) {
        return;
      }
      var existingSvg = containerElement.querySelector(".scanpath-overlay");
      if (existingSvg) {
        existingSvg.parentNode.removeChild(existingSvg);
      }
    },

    /**
     * Render an SVG scanpath overlay over containerElement visualizing fixation locations,
     * duration-scaled circles, sequence numbers, and directed saccade lines.
     */
    renderScanpath: function (fixations, containerElement) {
      if (!containerElement) {
        return;
      }

      // Remove any existing scanpath overlay in containerElement
      var existingSvg = containerElement.querySelector(".scanpath-overlay");
      if (existingSvg) {
        existingSvg.parentNode.removeChild(existingSvg);
      }

      // Filter fixations to containerElement (with 80px vertical and 50px horizontal margin)
      var rawFixations = Array.isArray(fixations) ? fixations : [];
      var safeFixations = filterFixationsToElement(
        rawFixations,
        containerElement,
        80,
        50
      );
      if (safeFixations.length === 0) {
        return;
      }

      // Ensure containerElement has relative positioning so absolute SVG overlays correctly
      var computedStyle = window.getComputedStyle(containerElement);
      if (computedStyle.position === "static") {
        containerElement.style.position = "relative";
      }

      var containerRect = containerElement.getBoundingClientRect();

      // Create SVG overlay element
      var svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("class", "scanpath-overlay");
      svg.style.cssText = [
        "position: absolute",
        "top: 0",
        "left: 0",
        "width: 100%",
        "height: 100%",
        "pointer-events: none",
        "z-index: 10",
        "overflow: visible",
      ].join(";");

      // Define arrowhead marker for directed saccade lines
      var defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
      var marker = document.createElementNS("http://www.w3.org/2000/svg", "marker");
      marker.setAttribute("id", "saccade-arrow");
      marker.setAttribute("viewBox", "0 0 10 10");
      marker.setAttribute("refX", "8");
      marker.setAttribute("refY", "5");
      marker.setAttribute("markerWidth", "6");
      marker.setAttribute("markerHeight", "6");
      marker.setAttribute("orient", "auto-start-reverse");

      var path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", "M 0 0 L 10 5 L 0 10 z");
      path.setAttribute("fill", "#e91e63");

      marker.appendChild(path);
      defs.appendChild(marker);
      svg.appendChild(defs);

      // Convert fixations to container-relative coordinates and clamp inside container bounds
      var points = safeFixations.map(function (fix) {
        var rawX = fix.x - containerRect.left;
        var rawY = fix.y - containerRect.top;

        var clampedX = Math.max(10, Math.min(containerRect.width - 10, rawX));
        var clampedY = Math.max(10, Math.min(containerRect.height - 10, rawY));

        return {
          x: clampedX,
          y: clampedY,
          duration: fix.duration || 100,
        };
      });

      // 1. Draw directed saccade lines between consecutive fixations
      for (var i = 0; i < points.length - 1; i++) {
        var p1 = points[i];
        var p2 = points[i + 1];

        var line = document.createElementNS("http://www.w3.org/2000/svg", "line");
        line.setAttribute("x1", p1.x);
        line.setAttribute("y1", p1.y);
        line.setAttribute("x2", p2.x);
        line.setAttribute("y2", p2.y);
        line.setAttribute("stroke", "#e91e63");
        line.setAttribute("stroke-width", "2");
        line.setAttribute("stroke-opacity", "0.75");
        line.setAttribute("marker-end", "url(#saccade-arrow)");

        svg.appendChild(line);
      }

      // 2. Draw fixation circles (radius scaled by duration) and sequence numbers
      points.forEach(function (pt, idx) {
        var radius = Math.max(12, Math.min(42, Math.sqrt(pt.duration) * 1.4));

        var group = document.createElementNS("http://www.w3.org/2000/svg", "g");

        var circle = document.createElementNS(
          "http://www.w3.org/2000/svg",
          "circle"
        );
        circle.setAttribute("cx", pt.x);
        circle.setAttribute("cy", pt.y);
        circle.setAttribute("r", radius);
        circle.setAttribute("fill", "rgba(233, 30, 99, 0.35)");
        circle.setAttribute("stroke", "#c2185b");
        circle.setAttribute("stroke-width", "2");

        var text = document.createElementNS("http://www.w3.org/2000/svg", "text");
        text.setAttribute("x", pt.x);
        text.setAttribute("y", pt.y + 4);
        text.setAttribute("text-anchor", "middle");
        text.setAttribute("font-size", "11px");
        text.setAttribute("font-weight", "bold");
        text.setAttribute("fill", "#880e4f");
        text.textContent = idx + 1;

        group.appendChild(circle);
        group.appendChild(text);
        svg.appendChild(group);
      });

      containerElement.appendChild(svg);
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
