"use strict";
for (const pre of document.querySelectorAll("pre")) {
  const b = document.createElement("button"), text = pre.textContent;
  b.type = "button"; b.textContent = "Copy";
  b.onclick = async () => { try { await navigator.clipboard.writeText(text); b.textContent = "Copied"; } catch (e) { b.textContent = "Select and copy"; } setTimeout(() => { b.textContent = "Copy"; }, 1500); };
  pre.append(b);
}
