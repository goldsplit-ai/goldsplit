const mermaidConfig = (dark) => ({
  startOnLoad: false,
  securityLevel: "loose",
  theme: dark ? "dark" : "base",
  themeVariables: {
    primaryColor: dark ? "#221d12" : "#f2e5c3",
    primaryTextColor: dark ? "#f1ece1" : "#16130e",
    primaryBorderColor: dark ? "#e0b24c" : "#b8871f",
    lineColor: dark ? "#9a9282" : "#6c6557",
    secondaryColor: dark ? "#17150f" : "#f3f0e7",
    tertiaryColor: dark ? "#0f0e0b" : "#fbfaf6",
    fontFamily: "Inter, ui-sans-serif, system-ui, sans-serif"
  },
  flowchart: { curve: "basis", htmlLabels: true }
});

const renderGoldsplitDiagrams = async (rerender = false) => {
  const blocks = Array.from(document.querySelectorAll("pre.mermaid"));
  const existing = rerender ? Array.from(document.querySelectorAll("div.mermaid[data-mermaid-source]")) : [];

  const nodes = blocks.map((block) => {
    const node = document.createElement("div");
    node.className = "mermaid";
    const source = block.textContent || "";
    node.dataset.mermaidSource = source;
    node.textContent = source;
    block.replaceWith(node);
    return node;
  });

  for (const node of existing) {
    node.removeAttribute("data-processed");
    node.textContent = node.dataset.mermaidSource || "";
    nodes.push(node);
  }

  if (!nodes.length || typeof mermaid === "undefined") return;

  try {
    const dark = document.body.getAttribute("data-md-color-scheme") === "slate";
    mermaid.initialize(mermaidConfig(dark));
    await mermaid.run({ nodes });
  } catch (error) {
    const message = error && error.message ? error.message : String(error);
    console.error(`Goldsplit diagram render failed: ${message}`);
  }
};

let themeObserverInstalled = false;
const watchThemeChanges = () => {
  if (themeObserverInstalled || !document.body) return;
  themeObserverInstalled = true;
  new MutationObserver((records) => {
    if (records.some((r) => r.attributeName === "data-md-color-scheme")) {
      void renderGoldsplitDiagrams(true);
    }
  }).observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
};

if (typeof document$ !== "undefined") {
  document$.subscribe(() => {
    watchThemeChanges();
    void renderGoldsplitDiagrams(false);
  });
} else {
  document.addEventListener("DOMContentLoaded", () => {
    watchThemeChanges();
    void renderGoldsplitDiagrams(false);
  });
}
