"use strict";

const labels = {
  modified: "Modified", added: "Added", removed: "Removed",
  moved: "Moved", split: "Split", merged: "Merged", review: "Needs review", unchanged: "Unchanged",
};
const form = document.querySelector("#upload-form");
const filters = document.querySelector("#filters");
const results = document.querySelector("#results");
const meta = document.querySelector("#review-meta");
const feedback = document.querySelector("#feedback");
const download = document.querySelector("#export");
const review = document.querySelector("#review");
const compare = document.querySelector("#compare");
const example = document.querySelector("#example");
let current;
let filter = "changes";
let sourceUrls = {};

function el(tag, text, css) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (css) node.className = css;
  return node;
}

function busy(value) {
  review.setAttribute("aria-busy", String(value));
  compare.disabled = value;
  example.disabled = value;
  for (const input of form.querySelectorAll("input")) input.disabled = value;
}

async function fetchReview(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(typeof error?.detail === "string" ? error.detail : "The comparison could not be completed.");
  }
  return response.json();
}

function setSources(urls) {
  for (const url of Object.values(sourceUrls)) {
    if (url.startsWith("blob:")) URL.revokeObjectURL(url);
  }
  sourceUrls = urls;
}

function render(data, isExample) {
  current = data;
  filter = "changes";
  const { before, after } = data.documents;
  meta.textContent = isExample
    ? "Example · Vendor Access Policy, v1 → v2"
    : before.name + " → " + after.name;
  const engine = data.engine;
  document.querySelector("#review-engine").textContent = [
    engine.semantic_embeddings ? "Lexical + local embeddings" : "Lexical retrieval",
    engine.contextual_merges && (engine.contextual_splits ? "Semantic split and merge search" : "Semantic merge search"),
    engine.cross_encoder && "Cross-encoder ranking",
    engine.optimizer !== "none" && engine.optimizer,
  ].filter(Boolean).join(" · ");
  const notices = document.querySelector("#notices");
  notices.replaceChildren(...data.notices.map(notice => el("p", notice, "notice")));
  notices.hidden = data.notices.length === 0;
  download.hidden = false;
  renderResults();
}

function renderResults() {
  const { counts, changes } = current;
  const activeCount = changes.length - counts.unchanged;
  filters.hidden = false;
  filters.replaceChildren();
  const options = [["changes", "All changes", activeCount],
    ...Object.entries(labels).map(([key, label]) => [key, label, counts[key]])];

  for (const [key, label, count] of options) {
    if (count === 0 && key !== "changes") continue;
    const button = el("button", label, "filter");
    button.type = "button";
    button.dataset.filter = key;
    button.setAttribute("aria-pressed", String(filter === key));
    button.append(el("span", count));
    button.addEventListener("click", () => {
      filter = key;
      renderResults();
      filters.querySelector('[data-filter="' + key + '"]').focus();
    });
    filters.append(button);
  }

  const visible = changes.filter(row => filter === "changes" ? row.kind !== "unchanged" : row.kind === filter);
  results.replaceChildren(...visible.map((row, index) => changeCard(row, index === 0)));
  if (visible.length === 0) results.append(el("p", "No changes found in the extracted text.", "empty"));
}

function changeCard(row, open) {
  const card = el("details", undefined, "change");
  card.open = open;
  const summary = el("summary");
  const clause = row.after || row.before;
  const title = clause.title || clause.evidence[0]?.quote.slice(0, 72) || "Untitled clause";
  summary.append(el("span", labels[row.kind], "kind " + row.kind), el("span", title, "change-title"));
  const evidence = el("div", undefined, "evidence-grid");
  const grouped = row.before_clauses.length > 1 || row.after_clauses.length > 1;
  evidence.append(
    quotePanel("before", row.before_clauses, grouped ? null : row.before_diff),
    quotePanel("after", row.after_clauses, grouped ? null : row.after_diff),
  );
  card.append(summary, evidence);
  if (row.kind === "review") {
    const note = row.before && row.after
      ? "Possible match. Verify that these passages refer to the same clause."
      : "This passage may match another clause. Verify it before treating it as an addition or removal.";
    card.append(el("p", note, "extra"));
  }
  if (row.local_summary) card.append(el("p", "Local model summary · " + row.local_summary, "extra"));
  if (row.alignment_signals.length || row.alternatives.length) card.append(alignmentDetails(row));
  if (row.kind !== "unchanged") card.append(decisionControl(row));
  return card;
}

function decisionControl(row) {
  const label = el("label", "Review decision", "decision");
  const select = el("select");
  for (const [value, text] of [["unreviewed", "Unreviewed"], ["confirmed", "Confirmed"], ["dismissed", "Dismissed"]]) {
    const option = el("option", text);
    option.value = value;
    select.append(option);
  }
  select.value = row.review_decision || "unreviewed";
  select.addEventListener("change", () => { row.review_decision = select.value; });
  label.append(select);
  return label;
}

function alignmentDetails(row) {
  const details = el("details", undefined, "alignment");
  details.append(el("summary", "Match evidence"));
  if (row.alignment_signals.length) {
    details.append(el("p", row.alignment_signals.join(" · ")));
  }
  if (row.alignment_score !== null) {
    details.append(el("p", "Heuristic match score " + row.alignment_score.toFixed(2)));
  }
  if (row.alternatives.length) {
    details.append(el("p", "Other possible matches"));
    const alternatives = el("ul");
    for (const alternative of row.alternatives) {
      const entry = el("li");
      for (const side of ["before", "after"]) {
        if (side === "after") entry.append(document.createTextNode(" → "));
        alternative[side].forEach((part, index) => {
          if (index) entry.append(document.createTextNode(" + "));
          entry.append(part.page ? pageLink(side, part.page, part.title) : document.createTextNode(part.title));
        });
      }
      alternatives.append(entry);
    }
    details.append(alternatives);
  }
  return details;
}

function pageLink(side, page, label) {
  const link = el("a", label || "Page " + page);
  link.href = sourceUrls[side] + "#page=" + page;
  link.target = "_blank";
  link.rel = "noopener";
  link.setAttribute("aria-label", (label ? label + ", " : "") + "open " +
    (side === "before" ? "previous" : "new") + " version on page " + page);
  return link;
}

function quotePanel(side, clauses, diff) {
  const previous = side === "before";
  const panel = el("div", undefined, "evidence " + (previous ? "previous" : "current"));
  panel.append(el("div", previous ? "Previous version" : "New version", "evidence-heading"));
  if (!clauses.length) {
    panel.append(el("p", "No matching passage", "muted"));
    return panel;
  }
  for (const clause of clauses) panel.append(passage(side, clause, diff));
  return panel;
}

function passage(side, clause, diff) {
  const node = el("div", undefined, "passage");
  const title = el("div", undefined, "passage-title");
  const citations = el("span", undefined, "page-links");
  const pages = new Set([clause.heading_page, ...clause.evidence.map(item => item.page)].filter(Boolean));
  for (const page of pages) citations.append(pageLink(side, page));
  const heading = clause.number?.startsWith("(") ? [clause.number, clause.title].filter(Boolean).join(" ")
    : [clause.number, clause.title].filter(Boolean).join(". ");
  title.append(el("p", heading, "clause-heading"), citations);
  node.append(title);
  const parents = (clause.parents || []).filter(scope => scope.text);
  if (parents.length) {
    const context = el("details", undefined, "source-quotes");
    context.append(el("summary", "Parent provisions"));
    for (const scope of parents) {
      const entry = el("p");
      if (scope.page) entry.append(pageLink(side, scope.page), document.createTextNode(" · "));
      entry.append(document.createTextNode([scope.number, scope.text].filter(Boolean).join(" ")));
      context.append(entry);
    }
    node.append(context);
  }
  const quote = el("p", undefined, "quote");
  if (diff === null) {
    quote.textContent = clause.evidence.map(part => part.quote).join(" ");
  } else {
    for (const piece of diff) {
      quote.append(piece.edited ? el("mark", piece.text) : document.createTextNode(piece.text));
    }
  }
  if (quote.textContent) node.append(quote);
  if (clause.evidence.length > 1) {
    const original = el("details", undefined, "source-quotes");
    original.append(el("summary", "View text by source page"));
    for (const part of clause.evidence) original.append(el("p", "Page " + part.page + " · " + part.quote));
    node.append(original);
  }
  return node;
}

function clearFeedback() {
  feedback.hidden = true;
  feedback.textContent = "";
}

function showError(error) {
  feedback.textContent = error.message;
  feedback.hidden = false;
  if (!current) results.replaceChildren(el("p", "Choose two PDFs to start a comparison.", "empty"));
}

async function showExample(reset) {
  clearFeedback();
  busy(true);
  try {
    const data = await fetchReview("/api/example");
    if (reset) {
      form.reset();
      for (const key of ["before", "after"]) document.querySelector("#" + key + "-name").textContent = "Choose PDF";
    }
    setSources({before: "/examples/before.pdf", after: "/examples/after.pdf"});
    render(data, true);
  } catch (error) {
    showError(error);
  } finally {
    busy(false);
  }
}

for (const key of ["before", "after"]) {
  const input = document.querySelector("#" + key);
  input.addEventListener("change", () => {
    document.querySelector("#" + key + "-name").textContent = input.files[0]?.name || "Choose PDF";
    clearFeedback();
  });
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  clearFeedback();
  const payload = new FormData(form);
  busy(true);
  try {
    const data = await fetchReview("/api/compare", {method: "POST", body: payload});
    setSources({
      before: URL.createObjectURL(payload.get("before")),
      after: URL.createObjectURL(payload.get("after")),
    });
    render(data, false);
  } catch (error) {
    showError(error);
  } finally {
    busy(false);
  }
});

example.addEventListener("click", () => showExample(true));
download.addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(current, null, 2) + "\n"], {type: "application/json"}));
  const link = el("a");
  link.href = url;
  link.download = "document-change-review.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
fetch("/api/config").then(response => response.json()).then(config => {
  document.querySelector("#model-choice").hidden = !config.local_explanations;
}).catch(() => {});
showExample(false);
