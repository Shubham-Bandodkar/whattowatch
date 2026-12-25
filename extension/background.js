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

// The Netflix panel asks for picks here: the extension may call plotline.co.in,
// a script running inside netflix.com may not (the browser blocks cross-site calls).
chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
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
