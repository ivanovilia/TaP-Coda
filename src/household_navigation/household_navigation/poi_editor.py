"""POI editor: open a saved map and tag points of interest by clicking.

  ros2 run household_navigation poi_editor ~/household_maps/flat.yaml
  (or: python3 -m household_navigation.poi_editor MAP.yaml [--locations FILE])

Mouse  left click on empty map  : new POI there; drag while holding = heading
       left drag on a POI        : move it
       right drag on a POI       : turn it (heading)
       middle drag / wheel       : pan / zoom
Panel  name, type, aliases (comma separated: what people may say), description,
       images (camera pictures of the place - add files now, or attach the nearest
       keyframe from a map_recorder session that recorded a camera)
Ctrl+S saves locations.yaml next to the map (the mission BT reads it).
No ROS needed: runs on the laptop with only python3-tk and PyYAML.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from household_navigation import locations as L
from household_navigation.map_image import default_locations_path, load_map

POI_COLORS = {"place": "#1f77b4", "table": "#d62728", "shelf": "#9467bd", "door": "#8c564b",
              "dock": "#2ca02c", "person": "#ff7f0e"}


class PoiEditor:
    def __init__(self, root: tk.Tk, map_yaml: str, loc_path: str | None):
        self.root = root
        self.map = load_map(map_yaml)
        self.loc_path = Path(loc_path).expanduser() if loc_path else default_locations_path(self.map)
        self.pois: dict[str, L.Location] = L.load(self.loc_path)
        self.dirty = False
        self.zoom = 2 if max(self.map.width, self.map.height) < 600 else 1
        self.base_img = tk.PhotoImage(file=str(self.map.image_path))
        self.img = None
        self.selected: str | None = None
        self._drag: tuple[str, str] | None = None  # (mode, poi)
        self._new_at: tuple[float, float] | None = None
        root.title(f"POI editor - {self.map.yaml_path.name} -> {self.loc_path}")
        self._build()
        self.redraw()
        self.refresh_list()

    # ------------------------------------------------------------------ UI
    def _build(self):
        r = self.root
        top = ttk.Frame(r)
        top.pack(side=tk.TOP, fill=tk.X)
        for txt, cmd in (("Save (Ctrl+S)", self.save), ("Zoom +", lambda: self.set_zoom(+1)),
                         ("Zoom -", lambda: self.set_zoom(-1)), ("Add image...", self.add_image),
                         ("Attach nearest keyframe", self.attach_keyframe), ("Show images", self.show_images),
                         ("Delete POI", self.delete)):
            ttk.Button(top, text=txt, command=cmd).pack(side=tk.LEFT, padx=2, pady=2)
        self.show_traj = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="trajectory / keyframes", variable=self.show_traj,
                        command=self.redraw).pack(side=tk.LEFT, padx=8)
        self.status = ttk.Label(top, text="")
        self.status.pack(side=tk.RIGHT, padx=6)

        body = ttk.Panedwindow(r, orient=tk.HORIZONTAL)
        body.pack(fill=tk.BOTH, expand=True)
        cf = ttk.Frame(body)
        self.canvas = tk.Canvas(cf, background="#808080", cursor="crosshair")
        xs = ttk.Scrollbar(cf, orient=tk.HORIZONTAL, command=self.canvas.xview)
        ys = ttk.Scrollbar(cf, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=xs.set, yscrollcommand=ys.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        cf.rowconfigure(0, weight=1)
        cf.columnconfigure(0, weight=1)
        body.add(cf, weight=4)

        side = ttk.Frame(body, padding=6)
        body.add(side, weight=1)
        self.listbox = tk.Listbox(side, height=12, exportselection=False)
        self.listbox.pack(fill=tk.X)
        self.listbox.bind("<<ListboxSelect>>", self._on_list)
        form = ttk.Frame(side)
        form.pack(fill=tk.X, pady=6)
        self.vars = {k: tk.StringVar() for k in ("name", "type", "aliases", "x", "y", "yaw", "description")}
        for i, (k, label) in enumerate((("name", "Name"), ("type", "Type"), ("aliases", "Aliases"), ("x", "x [m]"),
                                        ("y", "y [m]"), ("yaw", "Heading [deg]"), ("description", "Description"))):
            ttk.Label(form, text=label).grid(row=i, column=0, sticky="w")
            if k == "type":
                w = ttk.Combobox(form, textvariable=self.vars[k], values=L.TYPES, width=26)
            else:
                w = ttk.Entry(form, textvariable=self.vars[k], width=28)
            w.grid(row=i, column=1, sticky="ew", pady=1)
        ttk.Button(form, text="Apply", command=self.apply_form).grid(row=7, column=1, sticky="e", pady=4)
        self.images_lbl = ttk.Label(side, text="", wraplength=260, justify=tk.LEFT)
        self.images_lbl.pack(fill=tk.X)
        ttk.Label(side, text=__doc__.split("Mouse")[1].split("Ctrl+S")[0], wraplength=260,
                  justify=tk.LEFT, foreground="#555").pack(fill=tk.X, pady=8)

        c = self.canvas
        c.bind("<ButtonPress-1>", self._press)
        c.bind("<B1-Motion>", self._motion)
        c.bind("<ButtonRelease-1>", self._release)
        c.bind("<ButtonPress-3>", self._press_rotate)
        c.bind("<B3-Motion>", self._motion)
        c.bind("<ButtonRelease-3>", lambda e: self._end_drag())
        c.bind("<ButtonPress-2>", lambda e: c.scan_mark(e.x, e.y))
        c.bind("<B2-Motion>", lambda e: c.scan_dragto(e.x, e.y, gain=1))
        c.bind("<MouseWheel>", lambda e: self.set_zoom(1 if e.delta > 0 else -1))
        c.bind("<Button-4>", lambda e: self.set_zoom(+1))
        c.bind("<Button-5>", lambda e: self.set_zoom(-1))
        c.bind("<Motion>", self._hover)
        self.root.bind("<Control-s>", lambda e: self.save())
        self.root.bind("<Delete>", lambda e: self.delete())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

    # ------------------------------------------------------------------ coords
    def w2c(self, x, y):
        col, row = self.map.to_pixel(x, y)
        return (col + 0.5) * self.zoom, (row + 0.5) * self.zoom

    def c2w(self, cx, cy):
        return self.map.to_world(cx / self.zoom - 0.5, cy / self.zoom - 0.5)

    def _event_world(self, e):
        return self.c2w(self.canvas.canvasx(e.x), self.canvas.canvasy(e.y))

    # ------------------------------------------------------------------ drawing
    def set_zoom(self, step):
        z = max(1, min(8, self.zoom + step))
        if z != self.zoom:
            self.zoom = z
            self.redraw()

    def redraw(self):
        c = self.canvas
        c.delete("all")
        self.img = self.base_img.zoom(self.zoom) if self.zoom > 1 else self.base_img
        c.create_image(0, 0, image=self.img, anchor="nw")
        c.configure(scrollregion=(0, 0, self.map.width * self.zoom, self.map.height * self.zoom))
        if self.show_traj.get():
            pts = [self.w2c(x, y) for x, y in self.map.trajectory]
            if len(pts) > 1:
                c.create_line(*[v for p in pts for v in p], fill="#17becf", width=1)
            for img, x, y, _ in self.map.keyframes:
                cx, cy = self.w2c(x, y)
                c.create_oval(cx - 2, cy - 2, cx + 2, cy + 2, outline="#e377c2")
        ox, oy = self.w2c(0, 0)
        c.create_line(ox, oy, ox + 20, oy, fill="red", width=2)
        c.create_line(ox, oy, ox, oy - 20, fill="green", width=2)
        for name, p in self.pois.items():
            self._draw_poi(name, p)

    def _draw_poi(self, name, p):
        c = self.canvas
        cx, cy = self.w2c(p.x, p.y)
        col = POI_COLORS.get(p.type, "#1f77b4")
        r = 7 if name != self.selected else 10
        c.create_oval(cx - r, cy - r, cx + r, cy + r, fill=col, outline="white" if name == self.selected else "black",
                      width=2, tags=("poi", f"poi:{name}"))
        hx, hy = cx + 22 * math.cos(p.yaw), cy - 22 * math.sin(p.yaw)
        c.create_line(cx, cy, hx, hy, fill=col, width=3, arrow=tk.LAST, tags=("poi", f"poi:{name}"))
        c.create_text(cx + 10, cy + 10, text=name, anchor="nw", fill="black", font=("TkDefaultFont", 10, "bold"))

    def refresh_list(self):
        self.listbox.delete(0, tk.END)
        for n in sorted(self.pois):
            p = self.pois[n]
            self.listbox.insert(tk.END, f"{n}  [{p.type}]" + (f"  {len(p.images)} img" if p.images else ""))
        self.status.configure(text=("* unsaved  " if self.dirty else "") + f"{len(self.pois)} POIs")

    # ------------------------------------------------------------------ selection / form
    def select(self, name):
        self.selected = name
        p = self.pois.get(name)
        if p is None:
            for v in self.vars.values():
                v.set("")
            self.images_lbl.configure(text="")
        else:
            self.vars["name"].set(p.name)
            self.vars["type"].set(p.type)
            self.vars["aliases"].set(", ".join(p.aliases))
            self.vars["x"].set(f"{p.x:.2f}")
            self.vars["y"].set(f"{p.y:.2f}")
            self.vars["yaw"].set(f"{math.degrees(p.yaw):.0f}")
            self.vars["description"].set(p.description)
            self.images_lbl.configure(text="Images:\n" + ("\n".join(p.images) if p.images else "(none yet)"))
            names = sorted(self.pois)
            self.listbox.selection_clear(0, tk.END)
            self.listbox.selection_set(names.index(name))
        self.redraw()

    def _on_list(self, _e):
        sel = self.listbox.curselection()
        if sel:
            self.select(sorted(self.pois)[sel[0]])

    def apply_form(self):
        if self.selected not in self.pois:
            return
        p = self.pois.pop(self.selected)
        new = L.key(self.vars["name"].get()) or p.name
        if new != p.name and new in self.pois:
            messagebox.showerror("POI", f"'{new}' already exists")
            self.pois[p.name] = p
            return
        try:
            p.x, p.y = float(self.vars["x"].get()), float(self.vars["y"].get())
            p.yaw = math.radians(float(self.vars["yaw"].get()))
        except ValueError:
            messagebox.showerror("POI", "x, y and heading must be numbers")
        p.name = new
        p.type = self.vars["type"].get() or "place"
        p.aliases = [a.strip() for a in self.vars["aliases"].get().split(",") if a.strip()]
        p.description = self.vars["description"].get().strip()
        self.pois[new] = p
        self._changed(new)

    def _changed(self, select=None):
        self.dirty = True
        self.refresh_list()
        self.select(select if select is not None else self.selected)

    # ------------------------------------------------------------------ mouse
    def _poi_at(self, e):
        cx, cy = self.canvas.canvasx(e.x), self.canvas.canvasy(e.y)
        for item in self.canvas.find_overlapping(cx - 4, cy - 4, cx + 4, cy + 4):
            for t in self.canvas.gettags(item):
                if t.startswith("poi:"):
                    return t[4:]
        return None

    def _press(self, e):
        name = self._poi_at(e)
        if name:
            self.select(name)
            self._drag = ("move", name)
        else:
            self._new_at = self._event_world(e)

    def _press_rotate(self, e):
        name = self._poi_at(e)
        if name:
            self.select(name)
            self._drag = ("turn", name)

    def _motion(self, e):
        x, y = self._event_world(e)
        if self._drag:
            mode, name = self._drag
            p = self.pois[name]
            if mode == "move":
                p.x, p.y = x, y
            else:
                p.yaw = math.atan2(y - p.y, x - p.x)
            self.dirty = True
            self.select(name)
        elif self._new_at:
            self.canvas.delete("preview")
            sx, sy = self.w2c(*self._new_at)
            ex, ey = self.w2c(x, y)
            self.canvas.create_line(sx, sy, ex, ey, arrow=tk.LAST, width=3, fill="orange", tags="preview")

    def _release(self, e):
        if self._drag:
            return self._end_drag()
        if self._new_at is None:
            return
        x0, y0 = self._new_at
        x1, y1 = self._event_world(e)
        self._new_at = None
        self.canvas.delete("preview")
        yaw = math.atan2(y1 - y0, x1 - x0) if math.hypot(x1 - x0, y1 - y0) > 0.1 else 0.0
        name = simpledialog.askstring("New point of interest", "Name (e.g. sorting table, kitchen, home):",
                                      parent=self.root)
        if not name:
            return
        k = L.key(name)
        if k in self.pois:
            messagebox.showerror("POI", f"'{k}' already exists")
            return
        aliases = [name] if name.strip().lower() != k.replace("_", " ") else []
        typ = "table" if "table" in k else "place"
        self.pois[k] = L.Location(k, x0, y0, yaw, type=typ, aliases=aliases)
        self._changed(k)

    def _end_drag(self):
        self._drag = None
        self.refresh_list()

    def _hover(self, e):
        x, y = self._event_world(e)
        self.status.configure(text=("* unsaved  " if self.dirty else "") + f"{len(self.pois)} POIs   x={x:.2f} y={y:.2f}")

    # ------------------------------------------------------------------ images
    def _img_dir(self) -> Path:
        d = self.loc_path.parent / "poi_images"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _attach(self, src: Path):
        p = self.pois[self.selected]
        dst = self._img_dir() / f"{p.name}_{len(p.images) + 1}{src.suffix.lower()}"
        shutil.copy2(src, dst)
        p.images.append(os.path.relpath(dst, self.loc_path.parent))
        self._changed()

    def add_image(self):
        if self.selected not in self.pois:
            return messagebox.showinfo("Images", "Select a POI first")
        for f in filedialog.askopenfilenames(title="Pictures of this place",
                                             filetypes=[("images", "*.jpg *.jpeg *.png"), ("all", "*")]):
            self._attach(Path(f))

    def attach_keyframe(self):
        if self.selected not in self.pois:
            return messagebox.showinfo("Images", "Select a POI first")
        p = self.pois[self.selected]
        kf = self.map.nearest_keyframe(p.x, p.y)
        if kf is None:
            return messagebox.showinfo("Images", "No camera keyframe within 2 m (record with camera_topic set)")
        self._attach(Path(kf[0]))

    def show_images(self):
        p = self.pois.get(self.selected)
        if not p or not p.images:
            return
        for rel in p.images:
            path = (self.loc_path.parent / rel).resolve()
            opener = "xdg-open" if sys.platform.startswith("linux") else "open"
            try:
                subprocess.Popen([opener, str(path)])
            except OSError:
                messagebox.showinfo("Image", str(path))

    # ------------------------------------------------------------------ file
    def delete(self):
        if self.selected in self.pois and messagebox.askyesno("Delete", f"Delete {self.selected}?"):
            del self.pois[self.selected]
            self.selected = None
            self._changed(None)

    def save(self):
        L.save(self.loc_path, self.pois, map_yaml=str(self.map.yaml_path))
        self.dirty = False
        self.refresh_list()
        self.status.configure(text=f"saved {len(self.pois)} POIs to {self.loc_path}")

    def quit(self):
        if self.dirty and messagebox.askyesno("Unsaved", "Save POIs before closing?"):
            self.save()
        self.root.destroy()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map", nargs="?", help="map .yaml (default: ask)")
    ap.add_argument("--locations", help="POI file (default: locations.yaml next to the map)")
    a, _ros = ap.parse_known_args(argv)
    root = tk.Tk()
    root.geometry("1300x850")
    path = a.map or filedialog.askopenfilename(title="Open map", initialdir=os.path.expanduser("~/household_maps"),
                                               filetypes=[("Nav2 map", "*.yaml")])
    if not path:
        return 1
    PoiEditor(root, path, a.locations)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
