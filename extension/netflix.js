// Plotline on Netflix: when the Netflix search box holds a description ("a man escapes prison
// through a sewer pipe") instead of a name, offer to search it with Plotline, and show the
// best picks that are on Netflix India in a side panel. Clicking a pick searches it on Netflix.
(() => {
  const MIN_WORDS = 3;            // fewer words is probably a name: Netflix's own search handles it
  const IMG = "https://image.tmdb.org/t/p/w185";

  // Everything lives in a shadow root, so Netflix's styles and ours never mix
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
      background: #e50914; color: #fff; }
    .go:hover { filter: brightness(1.1); }
    .msg { color: #cfcbd9; font-size: 14px; line-height: 1.5; padding: 24px 4px; text-align: center; }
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
  <button class="chip" type="button" title="Search this description with Plotline">✦ <span></span></button>
  <aside class="panel" role="dialog" aria-label="Plotline picks">
    <div class="head"><b>✦ Plotline</b><span class="q"></span><button class="x" type="button" title="Close">✕</button></div>
    <div class="body"></div>
    <div class="foot">Picks on Netflix India. <a target="_blank" rel="noopener">See every app on plotline.co.in ↗</a></div>
  </aside>`;
  document.documentElement.appendChild(host);

  const $ = s => root.querySelector(s);
  const chip = $(".chip"), panel = $(".panel"), body = $(".body");
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  let current = "", asked = "";

  // What's in Netflix's search box: Netflix keeps it in the address (/search?q=...) as you type
  function netflixQuery() {
    if (!location.pathname.startsWith("/search")) return "";
    return (new URLSearchParams(location.search).get("q") || "").trim();
  }

  function update() {
    const q = netflixQuery();
    if (q === current) return;
    current = q;
    const isDescription = q.split(/\s+/).filter(Boolean).length >= MIN_WORDS;
    chip.classList.toggle("on", isDescription && !panel.classList.contains("on"));
    chip.querySelector("span").textContent = `Search “${q.length > 40 ? q.slice(0, 40) + "…" : q}” with Plotline`;
  }

  function open(q) {
    asked = q;
    chip.classList.remove("on");
    panel.classList.add("on");
    $(".q").textContent = `“${q}”`;
    $(".foot a").href = `https://plotline.co.in/?q=${encodeURIComponent(q)}`;
    body.innerHTML = `<div class="spin"></div><p class="msg">AI is searching Netflix India…</p>`;
    chrome.runtime.sendMessage({type: "recommend", q, services: "netflix"}, res => {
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
      body.innerHTML = `<p class="msg">Nothing on Netflix India fits that.<br>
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
          <button class="go" type="button" data-i="${i}">▶ Find on Netflix</button>
        </div>
      </div>`).join("");
    body.querySelectorAll(".go").forEach(b => b.onclick = () => {
      location.href = `/search?q=${encodeURIComponent(list[+b.dataset.i].title)}`;
    });
  }

  function close() { panel.classList.remove("on"); current = ""; update(); }

  chip.onclick = () => open(current);
  $(".x").onclick = close;
  document.addEventListener("keydown", e => { if (e.key === "Escape" && panel.classList.contains("on")) close(); }, true);

  // Netflix is a single-page app: the address changes without a page load, so check it often
  setInterval(update, 400);
  update();
})();
