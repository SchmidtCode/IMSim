/*
 * Simulation clock gate.
 *
 * dcc.Interval fires on a fixed clock whether or not the last update has been
 * drawn. Sending a server request on every fire lets requests overlap, and Dash
 * discards a response that a newer call of the same callback overtakes, so the
 * dashboard skipped days at high speeds. This gate keeps exactly one tick
 * request in flight:
 *
 * - onInterval sends a request when nothing is in flight.
 * - onAck clears the in-flight request when the server answers. If that answer
 *   took longer than one period, it sends the next request right away instead
 *   of waiting for the next fire.
 *
 * A request that never gets an answer (a failed or dropped call) stops blocking
 * after STALE_MIN_MS or four periods, whichever is longer.
 */
(function () {
  "use strict";

  var STALE_MIN_MS = 3000;
  var clock = { seq: 0, inflight: 0, sentAt: 0, days: 1, periodMs: 1000 };

  function noUpdate() {
    return window.dash_clientside.no_update;
  }

  function now() {
    return window.performance && typeof window.performance.now === "function"
      ? window.performance.now()
      : Date.now();
  }

  function readPace(pace) {
    if (pace && pace.interval_ms > 0) {
      clock.periodMs = pace.interval_ms;
    }
    if (pace && pace.days > 0) {
      clock.days = pace.days;
    }
  }

  function blocked(at) {
    return (
      clock.inflight !== 0 &&
      at - clock.sentAt < Math.max(STALE_MIN_MS, clock.periodMs * 4)
    );
  }

  function nextRequest(at) {
    clock.seq += 1;
    clock.inflight = clock.seq;
    clock.sentAt = at;
    return { seq: clock.seq, days: clock.days };
  }

  window.dash_clientside = window.dash_clientside || {};
  window.dash_clientside.imsimSimClock = {
    onInterval: function (nIntervals, pace, disabled) {
      readPace(pace);
      if (!nIntervals || disabled) {
        return noUpdate();
      }
      var at = now();
      // A late answer can trigger a send between two fires. Skip the next fire
      // when it would come less than half a period after that send.
      if (blocked(at) || (clock.sentAt && at - clock.sentAt < clock.periodMs / 2)) {
        return noUpdate();
      }
      return nextRequest(at);
    },

    onAck: function (ack, pace, disabled) {
      readPace(pace);
      // Ignore answers to requests that already timed out.
      if (!ack || ack.seq !== clock.inflight) {
        return noUpdate();
      }
      clock.inflight = 0;
      if (!ack.running || disabled) {
        return noUpdate();
      }
      if (now() - clock.sentAt >= clock.periodMs) {
        // Sending from a timeout starts a fresh callback chain. Returning the
        // request from here would form a cycle, which Dash drops.
        window.setTimeout(function () {
          var at = now();
          if (!blocked(at) && window.dash_clientside.set_props) {
            window.dash_clientside.set_props("tick-request", { data: nextRequest(at) });
          }
        }, 0);
      }
      return noUpdate();
    },
  };
})();
