"""Open a local, single-role KostMate annotation project."""

import argparse
import tkinter as tk
from datetime import date
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from scripts.custom_annotation import (CLASSES, CUSTOM_ROLES, EXPERIMENTAL_ROLE, METADATA, AnnotationProject, V1Suggestions,
                                       geometry, upright_rgb)
from scripts.prepare_v2 import IMAGE_TYPES


class Annotator:
    def __init__(self, root, project):
        self.root, self.project = root, project
        self.experimental = project.role == EXPERIMENTAL_ROLE
        self.index = project.data["index"]
        self.items = project.data["items"]
        self.photo = self.selected = self.drag = self.model = None
        self.mode = tk.StringVar(value="Add")
        self.label = tk.StringVar(value=CLASSES[0])
        self.metadata = {name: tk.StringVar() for name in METADATA}
        self.reviewer = tk.StringVar()
        self.notes = tk.StringVar()
        self.confidence = tk.StringVar(value="0.25")
        self.status = tk.StringVar(value="Import a batch of original photos to begin.")
        self.view = (0, 0, 1, 1)
        root.title(f"KostMate annotations · {project.role}" + (" · manual only" if project.role == "test" else ""))
        root.minsize(780, 550)
        root.geometry("1140x710")
        root.protocol("WM_DELETE_WINDOW", self.close)

        toolbar = ttk.Frame(root, padding=8)
        toolbar.pack(fill="x")
        if not self.experimental and not project.data.get("external"):
            ttk.Button(toolbar, text="Import photos", command=self.import_photos).pack(side="left", padx=3)
        for title, action in [("Previous", lambda: self.navigate(-1)), ("Next", lambda: self.navigate(1))]:
            ttk.Button(toolbar, text=title, command=action).pack(side="left", padx=3)
        if not self.experimental:
            ttk.Button(toolbar, text="Export reviewed YOLO", command=self.export).pack(side="left", padx=3)
        ttk.Label(toolbar, textvariable=self.status).pack(side="left", padx=8)

        sidebar = ttk.Frame(root, padding=10)
        sidebar.pack(side="right", fill="y")
        self.canvas = tk.Canvas(root, background="#151923", highlightthickness=0, takefocus=True)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _event: self.fit())
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.motion)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<Delete>", lambda _event: self.delete())
        self.canvas.bind("<Left>", lambda _event: self.navigate(-1))
        self.canvas.bind("<Right>", lambda _event: self.navigate(1))

        modes = ttk.Frame(sidebar)
        modes.pack(fill="x")
        for name in ("Add", "Edit"):
            ttk.Radiobutton(modes, text=name, value=name, variable=self.mode).pack(side="left")
        ttk.Label(sidebar, text="Add: drag a new box. Edit: drag a box or corner.", wraplength=255).pack(anchor="w", pady=4)
        labels = ttk.Combobox(sidebar, textvariable=self.label, values=CLASSES, state="readonly", width=28)
        labels.pack(fill="x")
        labels.bind("<<ComboboxSelected>>", self.relabel)
        ttk.Button(sidebar, text="Delete selected box", command=self.delete).pack(fill="x", pady=5)
        for key, label in zip(METADATA, ("Capture session ID", "Original image ID", "Product group IDs (separate with ;)",
                                         "Consent or rights reference")):
            state = "readonly" if key == "rights_ref" and (self.experimental or project.data.get("external")) else "normal"
            self.entry(sidebar, label, self.metadata[key], state=state)
        self.entry(sidebar, "Reviewer", self.reviewer)
        self.entry(sidebar, "Review notes (optional)", self.notes)
        ttk.Button(sidebar, text="Mark this photo reviewed", command=self.review).pack(fill="x", pady=7)
        if self.experimental:
            ttk.Label(sidebar, text="Pinterest discovery · usage rights unverified\nAnnotations stay in this project.",
                      wraplength=255).pack(anchor="w")
        elif project.role != "test":
            self.entry(sidebar, "V1 confidence", self.confidence)
            ttk.Button(sidebar, text="Suggest boxes with V1", command=self.suggest).pack(fill="x", pady=4)
        else:
            ttk.Label(sidebar, text="Independent test · manual annotation", wraplength=255).pack(anchor="w")
        self.load()

    @staticmethod
    def entry(parent, title, variable, *, state="normal"):
        ttk.Label(parent, text=title).pack(anchor="w", pady=(4, 0))
        ttk.Entry(parent, textvariable=variable, width=33, state=state).pack(fill="x")

    @property
    def item(self):
        return self.items[self.index] if self.items else None

    def save_fields(self):
        if self.item:
            self.project.update(self.index, metadata={key: field.get() for key, field in self.metadata.items()},
                                notes=self.notes.get())
            self.show_status()

    def close(self):
        self.save_fields()
        self.root.destroy()

    def import_photos(self):
        paths = filedialog.askopenfilenames(filetypes=[("Images", " ".join("*" + ext for ext in sorted(IMAGE_TYPES)))])
        if not paths:
            return
        self.save_fields()
        added, duplicates, errors = self.project.import_images(map(Path, paths))
        self.load()
        message = f"Imported {added}. Skipped {duplicates} exact copies."
        if errors:
            messagebox.showwarning("Import results", message + "\n\n" + "\n".join(errors[:10]))
        else:
            messagebox.showinfo("Import results", message)

    def navigate(self, amount):
        self.save_fields()
        if self.items:
            self.index = min(len(self.items) - 1, max(0, self.index + amount))
            self.project.data["index"] = self.index
            self.project.save()
            self.load()

    def show_status(self):
        if self.item:
            state = "Reviewed" if self.item["review"] else "Review pending"
            self.status.set(f"{self.index + 1}/{len(self.items)}   {self.item['original_filename']}   {state}")

    def load(self):
        if not self.item:
            return
        self.selected = self.drag = None
        self.photo = upright_rgb(self.project.folder / "images" / self.item["file"])
        for key, field in self.metadata.items():
            field.set(self.item[key])
        review = self.item["review"] or {}
        self.notes.set(self.item["notes"])
        if review and not self.reviewer.get():
            self.reviewer.set(review["reviewer"])
        self.fit()
        self.show_status()

    def fit(self):
        if self.photo is None:
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        screen = self.photo.copy()
        screen.thumbnail((max(1, width), max(1, height)), Image.Resampling.LANCZOS)
        self.view = ((width - screen.width) / 2, (height - screen.height) / 2, screen.width, screen.height)
        self.bitmap = ImageTk.PhotoImage(screen)
        self.canvas.delete("all")
        self.canvas.create_image(*self.view[:2], anchor="nw", image=self.bitmap)
        self.draw()

    def draw(self, boxes=None):
        self.canvas.delete("overlay")
        left, top, width, height = self.view
        for index, (cls, x1, y1, x2, y2) in enumerate(self.item["boxes"] if boxes is None else boxes):
            x1, x2 = left + width * x1, left + width * x2
            y1, y2 = top + height * y1, top + height * y2
            color = "#ffcb70" if index == self.selected else "#66f0ae"
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=2, tags="overlay")
            self.canvas.create_text(x1 + 3, y1 + 2, anchor="nw", text=CLASSES[cls], fill=color, tags="overlay")
            if index == self.selected:
                for x in (x1, x2):
                    for y in (y1, y2):
                        self.canvas.create_rectangle(x-4, y-4, x+4, y+4, fill=color, outline="#151923", tags="overlay")

    def coordinates(self, event):
        left, top, width, height = self.view
        return (event.x - left) / width, (event.y - top) / height

    def press(self, event):
        self.canvas.focus_set()
        if not self.item:
            return
        point = self.coordinates(event)
        if self.mode.get() == "Add" and all(0 <= value <= 1 for value in point):
            self.selected = None
            self.drag = (point, None, None)
        if self.mode.get() == "Edit":
            hit = self.hit_box(point)
            self.selected = hit[0] if hit else None
            if hit:
                cls, *box = self.item["boxes"][self.selected]
                self.label.set(CLASSES[cls])
                self.drag = (point, box, hit[1])
        self.draw()

    def hit_box(self, point):
        x, y = point
        _, _, width, height = self.view
        for index in reversed(range(len(self.item["boxes"]))):
            _, left, top, right, bottom = self.item["boxes"][index]
            for i, bx in enumerate((left, right)):
                for j, by in enumerate((top, bottom)):
                    if abs(x - bx) * width <= 7 and abs(y - by) * height <= 7:
                        return index, (i, j)
            if left <= x <= right and top <= y <= bottom:
                return index, None
        return None

    def dragged_boxes(self, event):
        start, original, corner = self.drag
        left, top, right, bottom = geometry(start, self.coordinates(event), original, corner)
        boxes = self.item["boxes"].copy()
        if (right - left) * self.view[2] < 2 or (bottom - top) * self.view[3] < 2:
            return boxes
        if original is None:
            boxes.append([CLASSES.index(self.label.get()), left, top, right, bottom])
        else:
            boxes[self.selected] = [boxes[self.selected][0], left, top, right, bottom]
        return boxes

    def motion(self, event):
        if self.drag:
            self.draw(self.dragged_boxes(event))

    def release(self, event):
        if self.drag:
            self.update_boxes(self.dragged_boxes(event))
            self.drag = None

    def update_boxes(self, boxes, *, assisted=False):
        self.project.update(self.index, boxes=boxes, assisted=assisted)
        self.draw()
        self.show_status()

    def relabel(self, _event):
        if self.mode.get() == "Edit" and self.selected is not None:
            boxes = self.item["boxes"].copy()
            boxes[self.selected] = [CLASSES.index(self.label.get()), *boxes[self.selected][1:]]
            self.update_boxes(boxes)

    def delete(self):
        if self.selected is not None:
            boxes = self.item["boxes"].copy()
            boxes.pop(self.selected)
            self.selected = None
            self.update_boxes(boxes)

    def suggest(self):
        if self.project.role == "test" or not self.item:
            return
        if self.item["boxes"] or self.item["review"]:
            messagebox.showwarning("V1 suggestions", "Suggestions are available for photos with no boxes and no completed review.")
            return
        try:
            self.root.configure(cursor="watch")
            self.root.update_idletasks()
            if self.model is None:
                self.model = V1Suggestions()
            boxes = self.model.detect(self.project.folder / "images" / self.item["file"], float(self.confidence.get()))
            self.update_boxes(boxes, assisted=True)
            messagebox.showinfo("V1 suggestions", f"{len(boxes)} suggestions. Check the labels and add all missed objects.")
        except Exception as error:
            messagebox.showerror("V1 suggestions unavailable", str(error))
        finally:
            self.root.configure(cursor="")

    def review(self):
        if not self.item:
            return
        self.save_fields()
        if self.experimental:
            question = "Save an experimental visual review with usage rights still unverified. "
        elif self.item.get("external_provenance"):
            question = "Confirm this downloaded photo has the recorded source and usage rights. "
        else:
            question = "Confirm this is an original photo with recorded permission. "
        question += "Did you check every visible target object and verify each box and class?"
        if not self.item["boxes"] and not self.experimental:
            question += " This photo will be a negative with no target objects."
        if messagebox.askyesno("Review this photo", question):
            try:
                self.project.review(self.index, self.reviewer.get(), reviewed_on=date.today().isoformat(),
                                    confirmed=True, notes=self.notes.get())
            except ValueError as error:
                messagebox.showerror("Review incomplete", str(error))
            self.show_status()

    def export(self):
        self.save_fields()
        folder = filedialog.askdirectory(title="Choose the parent folder for the reviewed YOLO export")
        if folder:
            try:
                messagebox.showinfo("YOLO export", str(self.project.export(Path(folder))))
            except (OSError, ValueError) as error:
                messagebox.showerror("YOLO export stopped", str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--role", choices=(*CUSTOM_ROLES, EXPERIMENTAL_ROLE), required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--external-selection", type=Path, help="Path to the role's selection.json")
    inputs.add_argument("--experimental-manifest", type=Path, help="Path to the quarantined experimental.json")
    args = parser.parse_args()
    project = AnnotationProject(args.project, args.role)
    if args.external_selection:
        added, copies, errors = project.import_external(args.external_selection)
        if errors:
            parser.error("\n".join(errors))
        print(f"Imported {added} external photos. {copies} already present.")
    if args.experimental_manifest:
        added, copies, errors = project.import_experimental(args.experimental_manifest)
        if errors:
            parser.error("\n".join(errors))
        print(f"Imported {added} experimental photos. {copies} already present.")
    root = tk.Tk()
    Annotator(root, project)
    root.mainloop()


if __name__ == "__main__":
    main()
