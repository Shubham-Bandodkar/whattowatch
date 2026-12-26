// Plotline on Netflix, Prime Video and JioHotstar: when the app's search box holds a description
// ("a man escapes prison through a sewer pipe") instead of a name, offer to search it with Plotline,
// and show the best picks that are on that app in India. Clicking a pick searches it in the app.
(() => {
  // Each app: Plotline's name for it, where its search text sits in the address, and its search page
  const SITES = {
    "www.netflix.com":   {service: "netflix", name: "Netflix",     color: "#e50914", param: "q", searchPage: /^\/search/,
                          search: t => `/search?q=${encodeURIComponent(t)}`},
    "www.primevideo.com":{service: "prime",   name: "Prime Video", color: "#1a98ff", param: "phrase", searchPage: /\/search/,
                          search: t => `/search?phrase=${encodeURIComponent(t)}`},
    "www.hotstar.com":   {service: "hotstar", name: "JioHotstar",  color: "#1f80e0", param: "search_query", searchPage: /\/(explore|search)/,
                          search: t => `/in/explore?search_query=${encodeURIComponent(t)}`},
  };
  const SITE = SITES[location.hostname];
  if (!SITE) return;
  const MIN_WORDS = 3;            // fewer words is probably a name: the app's own search handles it
  const IMG = "https://image.tmdb.org/t/p/w185";

  // Everything lives in a shadow root, so the app's styles and ours never mix
  const host = document.createElement("div");
  host.id = "plotline-ext";
  const root = host.attachShadow({mode: "open"});
  root.innerHTML = `
  <style>
    :host { all: initial; }
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif; }
    .chip { position: fixed; top: 84px; right: 4%; z-index: 2147483646; display: none; align-items: center; gap: 8px;
      max-width: min(460px, 90vw); padding: 10px 16px; border: 0; border-radius: 999px; cursor: pointer;
      color: #fff; font-size: 14px; font-weight: 600; background: linear-gradient(135deg, #ff7a45, #ff3d71);
      box-shadow: 0 10px 30px rgba(255, 61, 113, .35); }
    .chip.on { display: inline-flex; }
    .chip span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .chip button { all: unset; cursor: pointer; display: inline-flex; gap: 8px; min-width: 0; }
    .chip .go-chip { flex: 1; }
    .chip .nochip { padding: 0 2px 0 6px; opacity: .75; border-left: 1px solid rgba(255,255,255,.35); }
    .chip .nochip:hover { opacity: 1; }
    .chip:hover { filter: brightness(1.08); }
    .panel { position: fixed; top: 0; right: 0; bottom: 0; z-index: 2147483647; width: min(440px, 100vw);
      display: none; flex-direction: column; background: #0f0f15; color: #f3f1f7; border-left: 1px solid #26262f;
      box-shadow: -20px 0 60px rgba(0,0,0,.6); }
    .panel.on { display: flex; }
    .head { display: flex; align-items: center; gap: 10px; padding: 16px 18px; border-bottom: 1px solid #26262f; }
    .head b { font-size: 17px; }
    .head .q { flex: 1; min-width: 0; color: #a7a3b5; font-size: 13px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .x { border: 0; background: #1d1d26; color: #fff; width: 32px; height: 32px; border-radius: 50%; cursor: pointer; font-size: 16px; }
    .body { flex: 1; overflow-y: auto; padding: 14px 18px 24px; }
    .pick { display: grid; grid-template-columns: 74px 1fr; gap: 12px; padding: 12px; margin-bottom: 12px;
      border: 1px solid #26262f; border-radius: 14px; background: #15151d; }
    .poster { width: 74px; aspect-ratio: 2/3; border-radius: 8px; background: #23232d center/cover no-repeat; }
    .t { font-size: 15px; font-weight: 700; line-height: 1.25; }
    .t small { color: #a7a3b5; font-weight: 400; }
    .meta { color: #a7a3b5; font-size: 12px; margin-top: 3px; }
    .why { margin-top: 8px; font-size: 13px; line-height: 1.4; color: #e6e3ee; }
    .go { margin-top: 10px; border: 0; padding: 7px 12px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
      background: ${SITE.color}; color: #fff; }
    .go:hover { filter: brightness(1.1); }
    .msg { color: #cfcbd9; font-size: 14px; line-height: 1.5; padding: 24px 4px; text-align: center; }
    .newq { display: none; align-items: center; gap: 10px; padding: 10px 18px; background: #1b1b24;
      border-bottom: 1px solid #26262f; font-size: 13px; color: #cfcbd9; }
    .newq.on { display: flex; }
    .newq span { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .newq button { border: 0; padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 12px; font-weight: 700;
      color: #fff; background: linear-gradient(135deg, #ff7a45, #ff3d71); white-space: nowrap; }
    .note { font-size: 12px; color: #ffcf8a; background: rgba(255,170,60,.08); border: 1px solid rgba(255,170,60,.25);
      border-radius: 10px; padding: 8px 10px; margin-bottom: 12px; }
    .spin { width: 34px; height: 34px; margin: 30px auto 12px; border-radius: 50%;
      background: conic-gradient(#8c50ff, #ff3d71, #ff7a45, #ffd36b, #8c50ff);
      -webkit-mask: radial-gradient(circle, transparent 55%, #000 60%); mask: radial-gradient(circle, transparent 55%, #000 60%);
      animation: spin 1.2s linear infinite; }
    @keyframes spin { to { transform: rotate(360deg); } }
    .foot { padding: 12px 18px; border-top: 1px solid #26262f; font-size: 12px; color: #8d899b; }
    .foot a { color: #ff7a45; text-decoration: none; }
  </style>
  <div class="chip"><button class="go-chip" type="button" title="Search this description with Plotline">✦ <span></span></button><button class="nochip" type="button" title="Not now">✕</button></div>
  <aside class="panel" role="dialog" aria-label="Plotline picks">
    <div class="head"><b>✦ Plotline</b><span class="q"></span><button class="x" type="button" title="Close">✕</button></div>
    <div class="newq"><span></span><button type="button">✦ Search this</button></div>
    <div class="body"></div>
    <div class="foot">Picks on ${SITE.name} India. <a target="_blank" rel="noopener">See every app on plotline.co.in ↗</a></div>
  </aside>`;
  document.documentElement.appendChild(host);

  const $ = s => root.querySelector(s);
  const chip = $(".chip"), panel = $(".panel"), body = $(".body");
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  let current = "", asked = "", changedAt = 0;
  const dismissed = new Set();   // searches the person closed or waved away: don't offer them again
  const titleCheck = new Map();  // search -> true (a film/show name), false (a description) or "checking"
  let openedOn = "";      // the page the panel was opened on; leaving it (e.g. to play a title) closes the panel
  // The title "Find on ..." just searched (kept across the page load it causes), so it isn't offered as a search
  let jumpedTo = sessionStorage.getItem("plotline-jumped") || "";

  // What's in the app's search box: from the address when the app keeps it there (Netflix does, as you
  // type), otherwise from the search box itself. Only the search box is read, nothing else on the page.
  const SEARCH_BOX = 'input[type="search"], input[name*="search" i], input[placeholder*="search" i], input[aria-label*="search" i]';
  function appQuery() {
    const fromAddress = new URLSearchParams(location.search).get(SITE.param);
    if (fromAddress) return fromAddress.trim();
    const box = document.querySelector(SEARCH_BOX);
    return (box && box.value || "").trim().slice(0, 300);
  }

  const enoughWords = q => q.split(/\s+/).filter(Boolean).length >= MIN_WORDS;

  function update() {
    const isOpen = panel.classList.contains("on");
    if (isOpen && location.pathname !== openedOn) { close(); return; }   // left the search page: get out of the way
    // Only on the app's search page: an old search left in the box elsewhere (e.g. the home page) doesn't count
    const q = SITE.searchPage.test(location.pathname) ? appQuery() : "";
    if (q !== current) { current = q; changedAt = Date.now(); }
    // Once the typing pauses, ask whether it's a film/show name (the app's own search handles those)
    if (enoughWords(q) && !titleCheck.has(q) && Date.now() - changedAt >= 600 && chrome.runtime?.id) {
      titleCheck.set(q, "checking");
      chrome.runtime.sendMessage({type: "isTitle", q}, res => { titleCheck.set(q, !!res?.title); showChip(); });
    }
    showChip();
  }

  function showChip() {
    const q = current, isOpen = panel.classList.contains("on");
    const offer = enoughWords(q) && q !== jumpedTo && !dismissed.has(q)
      && (titleCheck.get(q) === false || !chrome.runtime?.id);
    // Panel open and the person searched something else: offer it (not run it, since Netflix updates on every keystroke)
    const fresh = isOpen && offer && q !== asked;
    $(".newq").classList.toggle("on", fresh);
    $(".newq span").textContent = fresh ? `New search: “${q}”` : "";
    chip.classList.toggle("on", offer && !isOpen);
    chip.querySelector("span").textContent = `Search “${q.length > 40 ? q.slice(0, 40) + "…" : q}” with Plotline`;
  }

  function open(q) {
    asked = q;
    openedOn = location.pathname;
    $(".newq").classList.remove("on");
    chip.classList.remove("on");
    panel.classList.add("on");
    $(".q").textContent = `“${q}”`;
    $(".foot a").href = `https://plotline.co.in/?q=${encodeURIComponent(q)}`;
    body.innerHTML = `<div class="spin"></div><p class="msg">AI is searching ${SITE.name} India…</p>`;
    // After the extension is reloaded or updated, a tab opened before that loses its link to it
    if (!chrome.runtime?.id) {
      body.innerHTML = `<p class="msg">Plotline was just updated. Refresh this page (Cmd+R / Ctrl+R) and try again.</p>`;
      return;
    }
    chrome.runtime.sendMessage({type: "recommend", q, services: SITE.service}, res => {
      if (asked !== q) return;   // a newer search took over
      if (!res || !res.ok) {
        body.innerHTML = `<p class="msg">${esc(res?.error || "Something went wrong. Please try again.")}</p>`;
        return;
      }
      render(res.data);
    });
  }

  function render(data) {
    const list = data.movies || [];
    if (!list.length) {
      body.innerHTML = `<p class="msg">Nothing on ${SITE.name} India fits that.<br>
        <a style="color:#ff7a45" target="_blank" rel="noopener" href="https://plotline.co.in/?q=${encodeURIComponent(asked)}">See where else it's streaming ↗</a></p>`;
      return;
    }
    const note = !data.llm_used && !data.title_search
      ? `<div class="note">AI picks are busy right now, so these are the closest matches.</div>` : "";
    body.innerHTML = note + list.map((m, i) => `
      <div class="pick">
        <div class="poster" style="${m.poster_path ? `background-image:url('${IMG}${esc(m.poster_path)}')` : ""}"></div>
        <div>
          <div class="t">${esc(m.title)} <small>${m.year ? `(${esc(m.year)})` : ""}</small></div>
          <div class="meta">${m.rating ? `★ ${Number(m.rating).toFixed(1)}` : ""}${m.media_type === "tv" ? " · Show" : ""}</div>
          ${m.reason ? `<div class="why">${esc(m.reason)}</div>` : ""}
          <button class="go" type="button" data-i="${i}">▶ Find on ${SITE.name}</button>
        </div>
      </div>`).join("");
    body.querySelectorAll(".go").forEach(b => b.onclick = () => {
      jumpedTo = list[+b.dataset.i].title;
      sessionStorage.setItem("plotline-jumped", jumpedTo);
      location.href = SITE.search(jumpedTo);
    });
  }

  function close() { panel.classList.remove("on"); dismissed.add(current); dismissed.add(asked); showChip(); }

  $(".go-chip").onclick = () => open(current);
  $(".nochip").onclick = () => { dismissed.add(current); showChip(); };
  $(".newq button").onclick = () => open(current);
  $(".x").onclick = close;
  document.addEventListener("keydown", e => { if (e.key === "Escape" && panel.classList.contains("on")) close(); }, true);

  // These apps are single-page apps: the address changes without a page load, so check often
  setInterval(update, 400);
  update();
})();
