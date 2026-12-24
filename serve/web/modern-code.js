// A small, bounded lexical pass for common code fences. The source stays in
// text nodes. Copy, export and sandboxed previews see the original text.
const languages = new Set("js javascript jsx ts typescript tsx json py python c cpp c++ csharp cs java go rs rust bash sh shell sql ruby".split(" "));
const keywords = new Set(("as async await break case catch class const continue def default delete do elif else enum except " +
  "export extends finally fn for from func function if impl import in int interface let match new None null package pass " +
  "public private raise return self static struct switch throw try type var void while with yield print echo true false " +
  "True False SELECT INSERT UPDATE FROM INTO WHERE AND OR JOIN GROUP BY ORDER LIMIT VALUES CREATE TABLE").split(" "));

export function tokens(source, language) {
  const lang = language.toLowerCase();
  if (!languages.has(lang) || source.length > 65536) return [];
  const parts = [];
  const hash = /^(python|py|bash|sh|shell|ruby)$/.test(lang);
  const pattern = /"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|`(?:[^`\\\n]|\\.)*`|\/\/[^\n]*|#[^\n]*|--[^\n]*|\b(?:0x[\da-fA-F]+|\d+(?:\.\d+)?)\b|[a-zA-Z_]\w*/g;
  for (const match of source.matchAll(pattern)) {
    const text = match[0];
    let kind;
    if (text.startsWith("//") && !hash || text[0] === "#" && hash || text.startsWith("--") && lang === "sql") kind = "comment";
    else if (/^["'`]/.test(text)) kind = "string";
    else if (/^\d/.test(text)) kind = "number";
    else if (keywords.has(text)) kind = "keyword";
    else if (source[match.index + text.length] === "(") kind = "call";
    else continue;
    if (parts.length >= 2500) return [];
    parts.push({start:match.index,text,kind});
  }
  return parts;
}

export function highlight(bubble) {
  for (const code of bubble.querySelectorAll(".st-code pre code:not([data-colored])")) {
    code.dataset.colored = "true";
    const source = code.textContent;
    const label = code.closest(".st-code").querySelector(".st-code__head span").textContent;
    const parts = tokens(source,label);
    if (!parts.length) continue;
    const fragment = document.createDocumentFragment();
    let offset = 0;
    for (const {start,text,kind} of parts) {
      fragment.append(source.slice(offset,start),node("span","syntax-"+kind,text));
      offset = start + text.length;
    }
    fragment.append(source.slice(offset));
    code.replaceChildren(fragment);
  }
}
