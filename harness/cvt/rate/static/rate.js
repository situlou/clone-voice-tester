"use strict";
const SCALES = {
  accent: ["¿Suena dominicano?", ["España o México", "Latinoamericano genérico", "Caribeño, pero no dominicano",
    "Casi todo dominicano, con fallos", "Suena como yo"]],
  natural: ["¿Suena humano?", ["Claramente un robot", "Más robot que humano", "Mitad y mitad",
    "Casi humano, con fallos", "Totalmente humano"]],
};
const $ = (id) => document.getElementById(id);
const started = Date.now();
let clip = null;
let played = false;
let busy = false;

function buttons() {
  return [...$("scale").children, $("broken")];
}

function refresh() {
  // A clip must be played before it can be scored; "broken" is always allowed.
  for (const b of $("scale").children) b.disabled = busy || !played;
  $("broken").disabled = busy;
}

function show(state) {
  const [title, labels] = SCALES[state.dimension];
  $("title").textContent = title;
  $("count").textContent = `${state.done} de ${state.total} clips`;
  $("bar").max = state.total;
  $("bar").value = state.done;
  if (!$("scale").children.length) {
    labels.forEach((text, i) => {
      const b = document.createElement("button");
      b.textContent = `${i + 1}. ${text}`;
      b.onclick = () => rate(i + 1, false);
      $("scale").append(b);
    });
  }
  clip = state.next;
  $("main").hidden = clip === null;
  $("end").hidden = clip !== null;
  played = false;
  if (clip) {
    $("audio").src = `/clip/${clip}`;
    $("audio").play().catch(() => {}); // the browser may block autoplay; the player still works
  } else {
    $("audio").pause();
  }
}

async function rate(score, broken) {
  if (busy || !clip || (!broken && !played)) return;
  busy = true;
  refresh();
  try {
    const r = await fetch("/rate", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ clip, score: broken ? null : score, broken }) });
    if (!r.ok) throw new Error(`error ${r.status}`);
    $("error").hidden = true;
    show(await r.json());
  } catch (e) {
    $("error").textContent = `No se guardó la nota (${e.message}). ¿Sigue abierta la terminal? Inténtalo otra vez.`;
    $("error").hidden = false;
  } finally {
    busy = false;
    refresh();
  }
}

$("audio").addEventListener("play", () => { played = true; refresh(); });
$("broken").onclick = () => rate(null, true);
document.addEventListener("keydown", (e) => {
  if (e.repeat || e.ctrlKey || e.altKey || e.metaKey) return;
  if (e.key >= "1" && e.key <= "5") rate(Number(e.key), false);
  if (e.key === " ") {
    e.preventDefault();
    $("audio").currentTime = 0;
    $("audio").play().catch(() => {});
  }
});
setInterval(() => { $("warn").hidden = Date.now() - started < 30 * 60 * 1000; }, 5000);
fetch("/state").then((r) => r.json()).then((s) => { show(s); refresh(); });
