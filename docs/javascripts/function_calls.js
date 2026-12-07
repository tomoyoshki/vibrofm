// Pygments gives a called function's name the same token class as a variable, so calls such as
// load_config(...) or trainer.fit(...) would look like plain names. Mark every name that is
// directly followed by "(" so extra.css can give it the function color. This covers the Markdown
// pages (.highlight) and the notebook cells (.highlight-ipynb).
function markFunctionCalls() {
  const names = document.querySelectorAll(
    ".highlight .n, .highlight .nb, .highlight-ipynb .n, .highlight-ipynb .nb"
  );
  for (const name of names) {
    const next = name.nextSibling;
    if (next instanceof Element && next.classList.contains("p") && next.textContent.startsWith("(")) {
      name.classList.add("vf-call");
    }
  }
}

// Material for MkDocs provides document$, which also fires after instant navigation.
if (typeof document$ !== "undefined") {
  document$.subscribe(markFunctionCalls);
} else {
  document.addEventListener("DOMContentLoaded", markFunctionCalls);
}
