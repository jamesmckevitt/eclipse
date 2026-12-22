// A menu of the versions in the header, beside the site name, and a
// banner on pages for an older or unreleased version, from the list Read the
// Docs gives each page. The menu replaces the Read the Docs flyout. Read the
// Docs adds this script to every version through the project's custom script
// setting, which points at the copy in the latest build, so the pages of
// older releases get them too. Built locally, the site has neither.
(function () {
  // A release's pages load the copy they were built with as well as the latest
  // one. The copy with the higher number draws the menu and banner, so raise it
  // when this script changes. The copy in v0.16.3 counts as 1.
  const edition = 2;
  if (window.eclipseVersions >= edition) return;
  window.eclipseVersions = edition;

  // Read the Docs only hands its list to pages that ask for this form of it.
  if (!document.querySelector('meta[name="readthedocs-addons-api-version"]')) {
    const meta = document.createElement("meta");
    meta.name = "readthedocs-addons-api-version";
    meta.content = "1";
    document.head.appendChild(meta);
  }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function menu(versions, release) {
    const topic = document.querySelector(".md-header__topic");
    if (!topic) return false;
    const old = topic.querySelector(".md-version");
    if (old) old.remove();

    // `stable` is shown as the release it points to, which is not listed twice.
    // `latest` is the master branch, and is shown as the development version.
    const name = (slug) => {
      if (slug === "latest") return "development";
      return slug === "stable" && release ? release : slug;
    };
    const box = element("div", "md-version");
    const current = element("button", "md-version__current", name(versions.current.slug));
    current.setAttribute("aria-label", "Select version");
    const list = element("ul", "md-version__list");
    // Read the Docs lists `latest` first. The current release goes above it.
    const order = (version) => ["stable", "latest"].indexOf(version.slug) + 1 || 3;
    const sorted = [...versions.active].sort((a, b) => order(a) - order(b));
    sorted.forEach((version) => {
      if (!version.urls || !version.urls.documentation || (release && version.slug === release)) return;
      let label = name(version.slug);
      if (version.slug === "stable" && release) label += " (current)";
      if (version.slug === "latest") label += " (unreleased)";
      const link = element("a", "md-version__link", label);
      link.href = version.urls.documentation;
      const item = element("li", "md-version__item");
      item.appendChild(link);
      list.appendChild(item);
    });
    box.append(current, list);
    topic.appendChild(box);
    return true;
  }

  function banner(versions, stable, release) {
    const old = document.querySelector(".version-banner");
    if (old) old.remove();
    const slug = versions.current.slug;
    const header = document.querySelector(".md-header");
    if (!header || !stable || slug === "stable" || slug === release) return;

    const text = versions.current.type === "tag"
      ? `This is the documentation for ECLIPSE ${slug}, an older version. `
      : "This is the documentation for unreleased code, which may have features your version does not. ";
    const inner = element("div", "md-banner__inner md-grid md-typeset", text);
    const link = element("a", "", release ? `Go to ${release}, the current release.` : "Go to the current release.");
    link.href = stable.urls.documentation;
    inner.appendChild(link);
    const box = element("aside", "md-banner md-banner--warning version-banner");
    box.appendChild(inner);
    header.before(box);
  }

  function show(data) {
    const versions = data && data.versions;
    if (!versions || !versions.current || !versions.active) return;
    const stable = versions.active.find((version) => version.slug === "stable");
    const aliases = stable && stable.aliases;
    const release = aliases && aliases.length ? aliases[0].slug : null;
    banner(versions, stable, release);
    if (menu(versions, release) && !document.getElementById("version-menu-style")) {
      const style = element("style", "", "readthedocs-flyout { display: none; }");
      style.id = "version-menu-style";
      document.head.appendChild(style);
    }
  }

  document.addEventListener("readthedocs-addons-data-ready", (event) => show(event.detail.data()));
  // The list may have come before this script ran.
  if (window.ReadTheDocsEventData) show(window.ReadTheDocsEventData.data());
})();
