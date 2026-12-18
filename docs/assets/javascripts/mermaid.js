const renderGoldsplitDiagrams = async () => {
  const blocks = Array.from(document.querySelectorAll("pre.mermaid"));
  if (!blocks.length) return;

  // SuperFences emits <pre><code>; Mermaid expects the diagram text directly
  // inside its target node. Normalize once so instant navigation cannot run a
  // second render over an already-generated SVG.
  const nodes = blocks.map((block) => {
    const node = document.createElement("div");
    node.className = "mermaid";
    node.textContent = block.textContent;
    block.replaceWith(node);
    return node;
  });

  try {
    const dark = document.body.getAttribute("data-md-color-scheme") === "slate";
    mermaid.initialize({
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
    await mermaid.run({ nodes });
  } catch (error) {
    const message = error && error.message ? error.message : String(error);
    console.error(`Goldsplit diagram render failed: ${message}`);
  }
};

if (typeof document$ !== "undefined") {
  document$.subscribe(() => void renderGoldsplitDiagrams());
} else {
  document.addEventListener("DOMContentLoaded", () => void renderGoldsplitDiagrams());
}
