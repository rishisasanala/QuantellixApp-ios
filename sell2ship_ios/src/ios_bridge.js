/* Sell 2 Ship for iOS: runs in every Sell-2-Ship page the app shows.
 *
 * The pages, numbers and charts all come from the Sell-2-Ship server, exactly
 * as on the desktop. This script only helps them work on an iPhone:
 *   1. lays the page out at the phone's width (iOS draws pages without a
 *      viewport tag 980 px wide and shrinks them, so the text becomes tiny);
 *   2. fits wide grids, cards, tables, charts and long words to the screen,
 *      so no text is cut off at the right edge (also in the frames the
 *      Marketplace samples show their dashboards in);
 *   3. passes downloads (PDF, CSV, Excel) to the app, which opens the iOS
 *      share sheet (Save to Files, AirDrop, Mail, Numbers, ...);
 *   4. opens links to other sites, mail and new windows outside the app;
 *   5. shows the pages' alert() and confirm() boxes, which the app's iOS web
 *      view would otherwise drop (confirm() would always answer Cancel).
 * It talks to the app through console messages that start with __S2S_IOS__:
 * (the iOS web view passes console messages of up to 3000 characters).
 * Running it again on the same page only refits the page.
 */
(function () {
  "use strict";
  var W = window;
  var D = document;
  if (W.__S2S_IOS__) {
    if (W.__s2sIosRefit) W.__s2sIosRefit();
    return;
  }
  W.__S2S_IOS__ = true;

  var TAG = "__S2S_IOS__:";
  var PHONE_MAX_WIDTH = 820; // wider than this (iPad, landscape) keeps the desktop layout
  var CHUNK = 2600; // characters of base64 per console message (the limit is 3000)

  function send(msg) {
    try {
      console.log(TAG + JSON.stringify(msg));
    } catch (e) {}
  }

  /* ---- 1. Phone width ---------------------------------------------------- */
  // The rules the fitting below uses; added to the page and to its frames.
  function addStyle(doc) {
    var head = doc.head || doc.getElementsByTagName("head")[0];
    if (!head || doc.getElementById("s2s-ios-style")) return;
    var style = doc.createElement("style");
    style.id = "s2s-ios-style";
    style.textContent =
      "html{-webkit-text-size-adjust:100%;text-size-adjust:100%}" +
      "@media (max-width:" + PHONE_MAX_WIDTH + "px){" +
      "html,body{overflow-x:hidden}" +
      "img,video,canvas{max-width:100%}" +
      "img{height:auto}" +
      "pre,code{white-space:pre-wrap;overflow-wrap:anywhere}" +
      // Closer cells; text wraps between words, numbers stay whole.
      ".s2s-ios-tight th,.s2s-ios-tight td{padding-left:6px!important;padding-right:6px!important;white-space:normal!important;overflow-wrap:break-word}" +
      ".s2s-ios-scroll-x{display:block!important;max-width:100%!important;overflow-x:auto!important;-webkit-overflow-scrolling:touch}" +
      "}";
    head.appendChild(style);
  }

  function ensureViewport() {
    var head = D.head || D.getElementsByTagName("head")[0];
    if (!head) return false;
    if (!D.querySelector('meta[name="viewport"]')) {
      var meta = D.createElement("meta");
      meta.name = "viewport";
      meta.content = "width=device-width, initial-scale=1";
      head.insertBefore(meta, head.firstChild);
      // Charts (Plotly, Chart.js) size themselves on resize.
      setTimeout(function () {
        try { W.dispatchEvent(new Event("resize")); } catch (e) {}
      }, 50);
    }
    addStyle(D);
    return true;
  }

  /* ---- 2. Fit to the screen --------------------------------------------- */
  function px(v) {
    var n = parseFloat(v);
    return isNaN(n) ? 0 : n;
  }

  function setImp(el, prop, value) {
    if (el.style.getPropertyValue(prop) !== value || el.style.getPropertyPriority(prop) !== "important") {
      el.style.setProperty(prop, value, "important");
      return 1;
    }
    return 0;
  }

  // Text cut short with "..." because the phone is narrower than the desktop.
  function cutShort(el, cs) {
    return el.children.length === 0 && cs.textOverflow === "ellipsis" && el.scrollWidth > el.clientWidth + 1;
  }

  function isOuterSvg(el) {
    return el.localName === "svg" && !el.ownerSVGElement;
  }

  function trackTotal(cs) {
    var parts = (cs.gridTemplateColumns || "").split(" ");
    var total = 0;
    for (var i = 0; i < parts.length; i++) total += px(parts[i]);
    var gap = px(cs.columnGap);
    if (gap && parts.length > 1) total += gap * (parts.length - 1);
    return total;
  }

  // Fits one document to its width: the page, or a frame in it.
  function makeFitter(W, D) {
    // Drawers, fixed bars and tables this script made scrollable are meant to
    // be like that: leave them and everything inside them alone.
    function leaveAlone(el) {
      for (var p = el; p && p !== D.body && p !== D.documentElement; p = p.parentElement) {
        if (p !== el && p.classList && p.classList.contains("s2s-ios-scroll-x")) return true;
        var cs = W.getComputedStyle(p);
        if (cs.position === "fixed" || cs.position === "sticky") return true;
      }
      return false;
    }

    // A block the page stacks on a phone (a column of flex items) that keeps
    // a size meant as its width on the desktop (flex-basis in px) as its
    // height, and so stands mostly empty: it takes its content's height.
    function standsEmpty(el, cs, r) {
      if (!/px$/.test(cs.flexBasis) || px(cs.flexBasis) < 48 || !el.firstElementChild) return false;
      var p = el.parentElement;
      if (!p) return false;
      var ps = W.getComputedStyle(p);
      if (ps.display.indexOf("flex") === -1 || ps.flexDirection.indexOf("column") !== 0) return false;
      var bottom = r.top + px(cs.paddingTop);
      for (var c = el.firstElementChild; c; c = c.nextElementSibling) {
        var cr = c.getBoundingClientRect();
        if (cr.height) bottom = Math.max(bottom, cr.bottom + px(W.getComputedStyle(c).marginBottom));
      }
      return r.bottom - px(cs.paddingBottom) - bottom > 48;
    }

    function fitPass(vw) {
      var changed = 0;
      var all = D.body ? D.body.getElementsByTagName("*") : [];
      var wide = [];
      // Read everything first, then write: one layout per pass.
      for (var i = 0; i < all.length; i++) {
        var el = all[i];
        if (el.namespaceURI !== "http://www.w3.org/1999/xhtml" && !isOuterSvg(el)) continue;
        var r = el.getBoundingClientRect();
        if (!r.width || !r.height) continue;
        if (r.left >= vw - 1) continue; // wholly off to the right: a closed drawer
        var cs = W.getComputedStyle(el);
        var gridTooWide = (cs.display === "grid" || cs.display === "inline-grid") && trackTotal(cs) > el.clientWidth + 1;
        // A box that fits, but whose single line of text runs past the screen.
        var textRunsOff = r.right <= vw + 0.5 && cs.whiteSpace === "nowrap" && cs.overflowX === "visible" &&
          r.left + el.scrollWidth > vw + 1 && el.children.length === 0;
        var empty = standsEmpty(el, cs, r);
        if (r.right <= vw + 0.5 && !gridTooWide && !textRunsOff && !cutShort(el, cs) && !empty) continue;
        wide.push([el, cs, gridTooWide, empty]);
      }
      // Parents come before their children: fix the outermost element, then
      // look at its children again in the next pass, after the new layout.
      var fixedParent = null;
      for (var j = 0; j < wide.length; j++) {
        var item = wide[j];
        var e = item[0];
        var s = item[1];
        if (fixedParent && fixedParent.contains(e)) continue;
        if (leaveAlone(e)) continue;
        var before = changed;
        changed += fitOne(e, s, item[2], vw, item[3]);
        if (changed > before) fixedParent = e;
      }
      return changed;
    }

    function fitOne(e, s, gridTooWide, vw, empty) {
      var changed = 0;
      var tag = e.tagName;
      if (empty) return setImp(e, "flex-basis", "auto");
      if (gridTooWide) {
        // A grid whose columns are wider than the screen: one column, as phones show it.
        return setImp(e, "grid-template-columns", "minmax(0, 1fr)");
      }
      if (isOuterSvg(e)) {
        if (!e.getAttribute("viewBox")) return 0;
        changed += setImp(e, "max-width", "100%");
        return changed + setImp(e, "height", "auto");
      }
      if (tag === "TABLE") {
        // Keep every column and value. First try closer cells with wrapping
        // text; if the table still does not fit, it scrolls sideways in its card.
        if (!e.classList.contains("s2s-ios-tight")) {
          e.classList.add("s2s-ios-tight");
          return 1;
        }
        if (e.classList.contains("s2s-ios-scroll-x")) return 0;
        e.classList.add("s2s-ios-scroll-x");
        return 1;
      }
      if (tag === "IMG" || tag === "CANVAS" || tag === "VIDEO" || tag === "IFRAME") {
        changed += setImp(e, "max-width", "100%");
        if (tag === "IMG") changed += setImp(e, "height", "auto");
        return changed;
      }
      if (tag === "PRE") {
        changed += setImp(e, "white-space", "pre-wrap");
        return changed + setImp(e, "overflow-wrap", "anywhere");
      }
      if (cutShort(e, s)) {
        // Shown in full on the desktop: here on more lines.
        changed += setImp(e, "white-space", "normal");
        changed += setImp(e, "overflow-wrap", "anywhere");
        return changed + setImp(e, "text-overflow", "clip");
      }
      var r = e.getBoundingClientRect();
      if (r.right <= vw + 0.5) {
        // The box fits but its text runs on past the screen on one line.
        changed += setImp(e, "white-space", "normal");
        return changed + setImp(e, "overflow-wrap", "anywhere");
      }
      var parent = e.parentElement;
      if (parent && parent !== D.body) {
        var ps = W.getComputedStyle(parent);
        if ((ps.display === "flex" || ps.display === "inline-flex") && ps.flexWrap === "nowrap" && ps.flexDirection.indexOf("row") === 0) {
          changed += setImp(parent, "flex-wrap", "wrap");
        }
      }
      // Anything else: no wider than its container, and long words wrap.
      changed += setImp(e, "max-width", "100%");
      changed += setImp(e, "min-width", "0");
      changed += setImp(e, "box-sizing", "border-box");
      if (s.whiteSpace === "nowrap" && r.width > vw) changed += setImp(e, "white-space", "normal");
      return changed + setImp(e, "overflow-wrap", "anywhere");
    }

    var fitting = false;
    return function fit() {
      if (fitting || !D.body) return;
      var vw = D.documentElement.clientWidth || W.innerWidth;
      if (!vw || vw > PHONE_MAX_WIDTH) return;
      fitting = true;
      try {
        for (var pass = 0; pass < 5; pass++) {
          if (!fitPass(vw)) break;
        }
      } catch (e) {
        // never break the page
      } finally {
        fitting = false;
      }
    };
  }
  var fitPage = makeFitter(W, D);

  /* Frames. The Marketplace samples show their dashboards in a frame of the
   * page: fit those too (a frame from another site cannot be reached). */
  function hasNewContent(records) {
    for (var i = 0; i < records.length; i++) {
      var added = records[i].addedNodes;
      for (var k = 0; k < added.length; k++) {
        var n = added[k];
        if (n.nodeType === 1 && (n.id === "s2s-ios-style" || n.localName === "meta")) continue;
        return true;
      }
    }
    return false;
  }

  // Chat messages, dashboards and charts arrive after a page has loaded.
  function watchDocument(doc) {
    try {
      new MutationObserver(function (records) {
        if (hasNewContent(records)) refit(300);
      }).observe(doc.documentElement, { childList: true, subtree: true });
    } catch (e) {}
  }

  // The sample pages make their frame as tall as its content and hide the
  // frame's own scrolling. Fitting can make the content taller: the frame
  // grows with it, or the end of the dashboard would be cut off.
  function growFrame(frame, fd, state) {
    if (!frame.style.height || fd.documentElement.style.overflow !== "hidden") return;
    var need = Math.max(fd.documentElement.scrollHeight, fd.body.scrollHeight);
    if (need > px(frame.style.height) + 1 && state.grown < 20) {
      state.grown++;
      frame.style.height = need + "px";
    }
  }

  function fitFrames(doc, depth) {
    var frames = doc.getElementsByTagName("iframe");
    for (var i = 0; i < frames.length; i++) {
      var frame = frames[i];
      if (!frame.__s2sIosSeen) {
        frame.__s2sIosSeen = true;
        frame.addEventListener("load", function () { refit(50); });
      }
      var fd = null;
      try { fd = frame.contentDocument; } catch (e) {}
      var fw = fd && frame.contentWindow;
      if (!fw || !fd.body) continue;
      var state = fw.__s2sIosFrame;
      if (!state || state.doc !== fd) {
        state = fw.__s2sIosFrame = { doc: fd, fit: makeFitter(fw, fd), grown: 0 };
        watchDocument(fd);
      }
      addStyle(fd);
      state.fit();
      growFrame(frame, fd, state);
      if (depth < 3) fitFrames(fd, depth + 1);
    }
  }

  var fitTimer = null;
  function refit(delay) {
    if (fitTimer) clearTimeout(fitTimer);
    fitTimer = setTimeout(function () {
      fitTimer = null;
      ensureViewport();
      fitPage();
      var vw = D.documentElement.clientWidth || W.innerWidth;
      if (vw && vw <= PHONE_MAX_WIDTH) {
        try { fitFrames(D, 1); } catch (e) {}
      }
    }, delay === undefined ? 250 : delay);
  }
  W.__s2sIosRefit = function () { refit(0); };

  /* ---- 3. Downloads --------------------------------------------------------- */
  var DOWNLOAD_HINTS = [".pdf", ".xlsx", ".xls", ".csv", ".zip", "/download", "sanity-check.xlsx", "/api/solution/pdf/", "/segment-download/"];

  function isDownload(url, anchor) {
    if (!url) return false;
    if (anchor && anchor.hasAttribute && anchor.hasAttribute("download")) return true;
    var u = String(url).toLowerCase();
    if (u.indexOf("blob:") === 0 || u.indexOf("data:") === 0) return !!anchor;
    var path = u.split("#")[0].split("?")[0];
    for (var i = 0; i < DOWNLOAD_HINTS.length; i++) {
      var h = DOWNLOAD_HINTS[i];
      if (h.charAt(0) === "." ? path.slice(-h.length) === h : path.indexOf(h) !== -1) return true;
    }
    return false;
  }

  function absolute(url) {
    try { return new URL(url, W.location.href).href; } catch (e) { return String(url); }
  }

  // Files the page makes itself (blob: links). The portal's security policy
  // does not let a page download its own blob: links again, so keep the files.
  var pageFiles = {};
  var makeUrl = URL.createObjectURL;
  URL.createObjectURL = function (obj) {
    var url = makeUrl.apply(URL, arguments);
    try {
      if (obj instanceof Blob) pageFiles[url] = obj;
    } catch (e) {}
    return url;
  };

  var nextId = 1;
  // Pass a file to the app in pieces of base64.
  function sendBase64(name, mime, b64) {
    var id = "d" + nextId++;
    var total = Math.ceil(b64.length / CHUNK) || 1;
    send({ t: "file", id: id, name: name || "", mime: mime || "", parts: total });
    for (var i = 0; i < total; i++) {
      send({ t: "part", id: id, i: i, d: b64.slice(i * CHUNK, (i + 1) * CHUNK) });
    }
  }

  function sendBlob(blob, name) {
    var reader = new FileReader();
    reader.onload = function () {
      var data = String(reader.result || "");
      var comma = data.indexOf(",");
      sendBase64(name, blob.type, comma >= 0 ? data.slice(comma + 1) : data);
    };
    reader.onerror = function () { send({ t: "fail", url: "", error: "read" }); };
    reader.readAsDataURL(blob);
  }

  function sendBytes(url, name) {
    if (pageFiles[url]) {
      sendBlob(pageFiles[url], name);
      return;
    }
    if (/^data:/i.test(url)) {
      var comma = url.indexOf(",");
      var meta = url.slice(5, comma);
      var body = url.slice(comma + 1);
      var isB64 = /;base64$/i.test(meta);
      var mime = meta.replace(/;base64$/i, "").split(";")[0];
      try {
        sendBase64(name, mime, isB64 ? body : btoa(unescape(encodeURIComponent(decodeURIComponent(body)))));
      } catch (e) {
        send({ t: "fail", url: "", error: "data link" });
      }
      return;
    }
    // A file on the server that needs this page's login: read it here.
    var xhr = new XMLHttpRequest();
    xhr.open("GET", url);
    xhr.responseType = "blob";
    xhr.withCredentials = true;
    xhr.onload = function () {
      if (xhr.status >= 200 && xhr.status < 300) sendBlob(xhr.response, name);
      else send({ t: "fail", url: url, error: "HTTP " + xhr.status });
    };
    xhr.onerror = function () { send({ t: "fail", url: url, error: "load failed" }); };
    xhr.send();
  }

  function download(url, anchor) {
    var name = anchor && anchor.getAttribute ? anchor.getAttribute("download") || "" : "";
    var abs = absolute(url);
    if (abs.indexOf("blob:") === 0 || abs.indexOf("data:") === 0) {
      sendBytes(abs, name);
    } else {
      // The app downloads it (the link carries the session id, no login needed).
      send({ t: "download", url: abs, name: name });
    }
  }
  W.__s2sIosDownload = function (url) { download(url, null); };
  // The app asks for this when a file needs the page's login.
  W.__s2sIosSendBytes = function (url, name) { sendBytes(absolute(url), name || ""); };

  // The iOS web view cannot print. On the desktop, Print saves these reports
  // as PDF; here the server's own PDF of the same report is downloaded.
  W.print = function () {
    var loc = W.location;
    var m = loc.pathname.match(/\/(?:api\/eda\/view|eda\/report)\/([^/?#]+)/);
    if (m) {
      download("/api/eda/download-pdf/" + m[1], null);
      return;
    }
    m = loc.pathname.match(/\/portal\/(?:dashboard|order-execution\/dashboard)\/([^/?#]+)/);
    if (m) {
      var sol = new URLSearchParams(loc.search).get("solution");
      download("/portal/api/solution/pdf/" + m[1] + "/" + (sol ? "?solution=" + encodeURIComponent(sol) : ""), null);
      return;
    }
    send({ t: "print", url: loc.href });
  };

  /* ---- 4. Links that leave the page ---------------------------------------- */
  function isOtherSite(url) {
    var abs = absolute(url);
    if (/^(mailto|tel|sms|maps|itms-apps|facetime):/i.test(abs)) return true;
    if (!/^https?:/i.test(abs)) return false;
    try { return new URL(abs).origin !== W.location.origin; } catch (e) { return false; }
  }

  function isExitApp(url) {
    try {
      var u = new URL(absolute(url));
      return u.origin === W.location.origin && /^\/exit-app\/?$/.test(u.pathname);
    } catch (e) {
      return false;
    }
  }

  D.addEventListener("click", function (ev) {
    if (ev.defaultPrevented) return;
    var a = ev.target && ev.target.closest ? ev.target.closest("a[href]") : null;
    if (!a) return;
    var href = a.getAttribute("href");
    if (!href || href.charAt(0) === "#" || /^javascript:/i.test(href)) return;
    if (isExitApp(a.href || href)) {
      // As on the desktop, Exit App stops the server. From a phone that is
      // the server on the computer, so ask first (once, instead of the page).
      ev.preventDefault();
      ev.stopImmediatePropagation();
      var exitUrl = absolute(a.href || href);
      showDialog(
        "Exit App stops the Sell-2-Ship server on the computer, as on the desktop. " +
          "Sell 2 Ship cannot open any page until the server is started again.",
        "Exit App",
        "Cancel",
        function () { W.location.href = exitUrl; }
      );
      return;
    }
    if (isDownload(a.href || href, a)) {
      ev.preventDefault();
      ev.stopImmediatePropagation();
      download(a.href || href, a);
      return;
    }
    var target = (a.getAttribute("target") || "").toLowerCase();
    if (isOtherSite(a.href || href) && (target === "_blank" || !/^https?:/i.test(a.href || href))) {
      ev.preventDefault();
      ev.stopImmediatePropagation();
      send({ t: "open", url: absolute(a.href || href) });
    }
  }, true);

  // Links clicked from scripts without being on the page (a.click()).
  var anchorClick = HTMLAnchorElement.prototype.click;
  HTMLAnchorElement.prototype.click = function () {
    if (!this.isConnected && this.href && isDownload(this.href, this)) {
      download(this.href, this);
      return;
    }
    return anchorClick.apply(this, arguments);
  };

  // window.open: downloads to the app, other sites outside the app. Same-site
  // pages are handled by the portal's own mobile script (same view).
  var pageOpen = W.open;
  W.open = function (url) {
    if (url && isDownload(url, null)) {
      download(url, null);
      return null;
    }
    if (url && isOtherSite(url)) {
      send({ t: "open", url: absolute(url) });
      return null;
    }
    return pageOpen ? pageOpen.apply(W, arguments) : null;
  };

  /* ---- 5. alert() and confirm() --------------------------------------------- */
  // In a box drawn in the page (its own shadow root, so the page's styles do
  // not change it). Boxes wait their turn.
  var dialogs = [];

  function addButton(row, label, cls, onTap) {
    var b = D.createElement("button");
    b.type = "button";
    b.className = cls;
    b.textContent = label;
    b.addEventListener("click", function (ev) {
      ev.stopPropagation();
      onTap();
    });
    row.appendChild(b);
  }

  function showNextDialog() {
    var item = dialogs[0];
    if (!item || !D.documentElement) return;
    var host = D.createElement("div");
    host.setAttribute("data-s2s-ios-dialog", "");
    host.style.cssText = "position:fixed;left:0;top:0;right:0;bottom:0;z-index:2147483647";
    var root = host.attachShadow ? host.attachShadow({ mode: "open" }) : host;
    root.innerHTML =
      "<style>" +
      ".back{position:fixed;left:0;top:0;right:0;bottom:0;background:rgba(15,23,42,.45);display:flex;" +
      "align-items:center;justify-content:center;padding:24px;box-sizing:border-box;" +
      "font:16px -apple-system,system-ui,sans-serif;-webkit-text-size-adjust:100%}" +
      ".box{background:#fff;color:#0f172a;border-radius:14px;width:100%;max-width:320px;" +
      "box-shadow:0 20px 50px rgba(0,0,0,.3);overflow:hidden}" +
      ".msg{margin:0;padding:20px 18px;white-space:pre-wrap;overflow-wrap:anywhere;text-align:center;" +
      "line-height:1.4;max-height:60vh;overflow:auto}" +
      ".row{display:flex;border-top:1px solid #e2e8f0}" +
      "button{flex:1;border:0;background:none;padding:13px 8px;font:inherit;font-weight:600;color:#2563eb}" +
      "button+button{border-left:1px solid #e2e8f0}" +
      ".cancel{font-weight:400}" +
      "</style>" +
      "<div class='back'><div class='box' role='alertdialog' aria-modal='true'>" +
      "<p class='msg'></p><div class='row'></div></div></div>";
    root.querySelector(".msg").textContent = item.message;
    var row = root.querySelector(".row");
    function close(ok) {
      if (host.parentNode) host.parentNode.removeChild(host);
      dialogs.shift();
      if (ok && item.onOk) {
        try { item.onOk(); } catch (e) {}
      }
      showNextDialog();
    }
    if (item.cancel) addButton(row, item.cancel, "cancel", function () { close(false); });
    addButton(row, item.ok, "ok", function () { close(true); });
    (D.body || D.documentElement).appendChild(host);
  }

  function showDialog(message, ok, cancel, onOk) {
    dialogs.push({ message: message == null ? "" : String(message), ok: ok, cancel: cancel, onOk: onOk });
    if (dialogs.length === 1) showNextDialog();
  }

  W.alert = function (message) {
    showDialog(message, "OK", null, null);
  };

  // confirm() must answer at once, before the user has tapped anything. So it
  // answers Cancel and shows the box; OK then taps the same button (or sends
  // the same form) again, and this time confirm() answers OK.
  var confirmedRuns = 0;
  W.confirm = function (message) {
    if (confirmedRuns > 0) {
      confirmedRuns--;
      return true;
    }
    var ev = W.event;
    var target = ev && ev.target;
    while (target && !(target instanceof HTMLElement)) target = target.parentNode;
    var again = null;
    if (ev && ev.type === "click" && target) {
      again = function () { target.click(); };
    } else if (ev && ev.type === "submit" && target && target.tagName === "FORM") {
      var submitter = ev.submitter || null;
      again = function () {
        if (target.requestSubmit) target.requestSubmit(submitter);
        else target.submit();
      };
    }
    if (!again) {
      // Not from a tap: nothing to run again, so go on as OK would.
      showDialog(message, "OK", null, null);
      return true;
    }
    showDialog(message, "OK", "Cancel", function () {
      confirmedRuns = 1;
      try { again(); } finally { confirmedRuns = 0; }
    });
    return false;
  };

  /* ---- Start ------------------------------------------------------------ */
  ensureViewport();
  if (D.readyState === "loading") {
    D.addEventListener("DOMContentLoaded", function () { refit(0); });
  } else {
    refit(0);
  }
  W.addEventListener("load", function () { refit(100); });
  W.addEventListener("resize", function () { refit(200); });
  W.addEventListener("orientationchange", function () { refit(300); });
  watchDocument(D);
  send({ t: "ready", url: W.location.href });
})();
