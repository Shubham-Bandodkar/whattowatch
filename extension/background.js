// Plotline extension: talks to plotline.co.in for the Netflix panel, and adds the right-click menu.
const API = "https://plotline.co.in";

// Right-click any selected text -> "Find on Plotline" opens the site with that search
chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({id: "find", title: "Find “%s” on Plotline", contexts: ["selection"]});
});
chrome.contextMenus.onClicked.addListener(info => {
  const text = (info.selectionText || "").trim().slice(0, 500);
  if (text) chrome.tabs.create({url: `${API}/?q=${encodeURIComponent(text)}`});
});

// The toolbar icon opens the site
chrome.action.onClicked.addListener(() => chrome.tabs.create({url: API}));

// Is this search the name of a film or show (Netflix finds those itself), or a description for Plotline?
// Asks Plotline's title suggestions (no AI, a few ms). "money heist berlin" and "stranger things season 4"
// count as names too: the words before the last one (or two, when the last is a number) are a title.
const norm = s => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
async function titlesFor(q) {
  const r = await fetch(`${API}/api/suggest?q=${encodeURIComponent(q.slice(0, 100))}`);
  return r.ok ? ((await r.json()).results || []).map(t => norm(t.title)) : [];
}
async function isTitle(q) {
  const full = norm(q), words = full.split(" ");
  if (!full || full.length > 100) return false;
  const shorter = [words.slice(0, -1).join(" ")];
  if (/^\d+$/.test(words.at(-1)) && words.length > 3) shorter.push(words.slice(0, -2).join(" "));
  const names = [full, ...shorter.filter(s => s.split(" ").length >= 2)];
  if ((await titlesFor(full)).includes(full)) return true;
  const shortest = names.at(-1);
  return shortest !== full && (await titlesFor(shortest)).some(t => names.includes(t));
}

// The Netflix panel asks for picks here: the extension may call plotline.co.in,
// a script running inside netflix.com may not (the browser blocks cross-site calls).
chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  if (msg?.type === "isTitle") {
    isTitle(msg.q).then(title => reply({title}), () => reply({title: false}));
    return true;
  }
  if (msg?.type !== "recommend") return;
  const url = `${API}/api/recommend?q=${encodeURIComponent(msg.q)}&services=${encodeURIComponent(msg.services || "netflix")}`;
  fetch(url)
    .then(async r => {
      const data = await r.json().catch(() => ({}));
      reply(r.ok ? {ok: true, data} : {ok: false, error: typeof data.detail === "string" ? data.detail : `Error ${r.status}`});
    })
    .catch(() => reply({ok: false, error: "Couldn't reach Plotline. Check your connection and try again."}));
  return true;   // keeps the reply channel open for the async answer
});
