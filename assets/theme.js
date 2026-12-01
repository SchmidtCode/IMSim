(function () {
  "use strict";

  // The user's explicit choice lives in the "theme-preference-store" dcc.Store.
  // Until they pick one, the app follows the operating system setting.
  var PREFERENCE_KEY = "theme-preference-store";
  // Before preferences existed, the theme was saved under "theme-store" and
  // defaulted to light, so only a saved "dark" is a deliberate choice.
  var LEGACY_KEY = "theme-store";
  var query =
    typeof window.matchMedia === "function"
      ? window.matchMedia("(prefers-color-scheme: dark)")
      : null;

  function isTheme(value) {
    return value === "dark" || value === "light";
  }

  function readStored(key) {
    try {
      return JSON.parse(window.localStorage.getItem(key));
    } catch (_err) {
      return null;
    }
  }

  function systemTheme() {
    return query && query.matches ? "dark" : "light";
  }

  function resolveTheme(preference, system) {
    if (isTheme(preference)) {
      return preference;
    }
    if (readStored(LEGACY_KEY) === "dark") {
      return "dark";
    }
    return isTheme(system) ? system : systemTheme();
  }

  window.imsimTheme = { resolve: resolveTheme, system: systemTheme };

  // Paint the page background in the right theme before Dash renders the app.
  document.documentElement.setAttribute(
    "data-imsim-theme",
    resolveTheme(readStored(PREFERENCE_KEY), null)
  );

  function publishSystemTheme() {
    var theme = systemTheme();
    if (
      window.dash_clientside &&
      typeof window.dash_clientside.set_props === "function"
    ) {
      try {
        window.dash_clientside.set_props("system-theme-store", { data: theme });
      } catch (_err) {
        // The store is not mounted yet; the initial resolve reads the media query.
      }
    }
  }

  if (query) {
    if (typeof query.addEventListener === "function") {
      query.addEventListener("change", publishSystemTheme);
    } else if (typeof query.addListener === "function") {
      query.addListener(publishSystemTheme);
    }
  }
})();
