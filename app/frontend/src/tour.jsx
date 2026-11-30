import { driver } from "driver.js";
import "driver.js/dist/driver.css";
import { useEffect, useState } from "react";
import { createPortal } from "react-dom";

// Short tours, one per screen, showing how to get the best results (the numbers come from experiments/app-testbench).
// Why this shape: up-front tutorials are mostly skipped and don't improve task success, help at the moment of need
// does better (NN/g); 3-4-step tours are completed most, and tours people start themselves about twice as often
// (Chameleon's benchmarks). Reference app: Figma (an opt-in offer, tooltips beside the real controls, shortcuts named).
// driver.js (MIT) draws the spotlight; arrow keys move, Esc closes.
export const TOURS = {
  projects: {
    name: "the Projects page",
    steps: [
      ["[data-tour=new]", "Start a project", "Name it and add your labels as plain everyday words (car, bicycle, scratch): <b>Find my labels</b> searches each photo for those words, and <b>Find everything</b> suggests more labels as you go. Then pick <b>Whole objects</b> or <b>Small details</b>: it decides what a first click outlines."],
      ["[data-tour=sample]", "Or try the sample", "Five street photos with labels and instructions, ready to annotate: the quickest way to see what the AI does."],
      ["[data-tour=cardmenu]", "Each project's menu", "Rename it, <b>back it up</b> (one .zip with everything) or delete it. <b>Import backup</b>, top right, brings a backup back."],
    ],
  },
  project: {
    name: "this project",
    steps: [
      ["[data-tour=drop]", "Add images", "Drop images or a whole folder here, or browse. Images already in the project are left out, so adding a folder again only adds what's new. To remove images, tick them (top-left of each) and delete."],
      ["[data-tour=settings]", "Write instructions first", "In <b>Settings</b>: what counts as each label and how to handle unclear cases (e.g. “car: include the mirrors”). They're shown while annotating and go into the export, so everyone labels the same way."],
      ["[data-tour=start]", "Start annotating", "Opens the first image that isn't done yet."],
      ["[data-tour=test]", "How much time does the AI save? (optional)", "The <b>Timed test</b> times you on the images still to do, with the AI off and on in turns, and ends with a report to download."],
      ["[data-tour=export]", "When every image is done", "Export the dataset (COCO or YOLO, split 70/20/10), or back up the whole project. Everything is saved as you work: there's nothing to save by hand."],
    ],
  },
  annotate: {
    name: "the annotation screen",
    steps: [
      ["[data-tour=find]", "1 · Let the AI find objects first", "<b>Find my labels</b> looks for your label names (about 7 in 10 medium and large everyday objects in our tests). <b>Find everything</b>, next to it, suggests objects of any kind with their names (trees, traffic lights, bags…); a new name becomes a label when you accept it. Accept ✓ or reject ✗ each in <b>Proposed</b>. Neither finds small defects."],
      ["[data-tour=dock]", "2 · Outline what's left", "<b>Click</b> an object and the AI outlines it; click the next one and it becomes its own object (one Save labels them all). Missed a part? Click it (<b>Shift</b>+click for a separate piece). Too much? <b>Right-click</b> it. Only part of a big object? <b>Tab</b> for bigger. Thin or crowded objects: <b>Box</b> (B). Stray bits: <b>Erase</b> (E)."],
      ["[data-tour=label]", "3 · Label and save", "The best-matching label comes first (right about 85% of the time once you've saved a few). Press its number (1–9), then <b>Enter</b> to save."],
      ["[data-tour=done]", "4 · Done when all are saved", "<b>N</b> marks the image done and opens the next. Only done images go into the export and teach the learning loop, so save every object first; the app won't let you leave with one unsaved."],
    ],
  },
};

const seen = (k) => {
  try {
    return localStorage.getItem(`tour:${k}`) === "seen";
  } catch {
    return true; // storage blocked: don't keep offering
  }
};
const markSeen = (k) => {
  try {
    localStorage.setItem(`tour:${k}`, "seen");
  } catch {
    /* a per-viewer convenience only */
  }
};

export function startTour(k) {
  markSeen(k);
  driver({
    steps: TOURS[k].steps.map(([element, title, description]) => ({ element, popover: { title, description } })),
    showProgress: true,
    progressText: "{{current}} of {{total}}",
    nextBtnText: "Next",
    prevBtnText: "Back",
    doneBtnText: "Got it",
    popoverClass: "tour",
    stagePadding: 6,
    stageRadius: 10,
    overlayOpacity: 0.6,
    skipMissingElement: true, // e.g. no project card yet, or Find my labels with AI off
  }).drive();
}

// The "?" button that replays this screen's tour, and the first-visit offer in the corner (opt-in, like Figma's)
export function Tour({ screen }) {
  const [offer, setOffer] = useState(() => !seen(screen));
  useEffect(() => setOffer(!seen(screen)), [screen]);
  const go = () => {
    setOffer(false);
    startTour(screen);
  };
  const t = TOURS[screen];
  return (
    <>
      <button className="tourbtn" onClick={go} aria-label={`Tour of ${t.name}`} data-tip="Show me around" title="Show me around">
        ?
      </button>
      {/* into the body: the top bar's backdrop-filter makes it the box that position: fixed is measured from, which
          pushed the offer above the screen on the projects pages */}
      {offer &&
        createPortal(
        <aside className="touroffer" aria-label="Tour">
          <b>New here?</b>
          <span>
            A {t.steps.length}-step tour of {t.name}: how to get the best results out of it.
          </span>
          <div>
            <button className="primary" onClick={go}>
              Show me around
            </button>
            <button
              className="ghost"
              onClick={() => {
                markSeen(screen);
                setOffer(false);
              }}
            >
              No thanks
            </button>
          </div>
        </aside>,
          document.body,
        )}
    </>
  );
}
