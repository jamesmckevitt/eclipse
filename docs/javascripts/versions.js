// A menu of the released versions in the header, beside the site name, from
// the list Read the Docs gives each page. Each entry opens that version's home
// page. Built locally, the site has no list and no menu.
(function () {
  function show(data) {
    const topic = document.querySelector(".md-header__topic");
    if (!topic || !data || !data.versions || !data.versions.current) return;
    const old = topic.querySelector(".md-version");
    if (old) old.remove();

    const menu = document.createElement("div");
    menu.className = "md-version";
    const current = document.createElement("button");
    current.className = "md-version__current";
    current.setAttribute("aria-label", "Select version");
    current.textContent = data.versions.current.slug;
    const list = document.createElement("ul");
    list.className = "md-version__list";
    data.versions.active.filter((version) => version.urls.documentation).forEach((version) => {
      const item = document.createElement("li");
      item.className = "md-version__item";
      const link = document.createElement("a");
      link.className = "md-version__link";
      link.href = version.urls.documentation;
      link.textContent = version.slug;
      item.appendChild(link);
      list.appendChild(item);
    });
    menu.append(current, list);
    topic.appendChild(menu);
  }

  document.addEventListener("readthedocs-addons-data-ready", (event) => show(event.detail.data()));
  // The list may have come before this script ran.
  if (window.ReadTheDocsEventData) show(window.ReadTheDocsEventData.data());
})();
