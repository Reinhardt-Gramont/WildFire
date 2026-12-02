"""
3D Wildfire Simulator  -  Python / Streamlit port
=================================================
Direct port of the original HTML/Three.js simulator.

* Fire is a set of "fire agents" (position, heading, intensity, age) that sense fuel,
  burn it, spread to neighbours (wind, slope, fuel, humidity, rain, temperature) and
  throw embers downwind.
* Fire crews, wildlife and embers are agents as well.
* Terrain: flat / hills / mountain / canyon + 7 grass biomes with ponds, snow, gullies.

Run:   streamlit run wildfire_app.py
"""
import math
import random
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =====================================================================================
# Constants / presets (identical to the HTML version)
# =====================================================================================
N = 100
K = N / 50

BIOMES = {
    "grassland": dict(n="Grassland", p=.30, burn=2, h=.22, wind=1, dry=.05, wet=.03, c="#5fae4a", tc="#2f6b35", land="hills", rel=1, forest=12, rk=.9, feat="", d="Rolling green hills with scattered woodlots."),
    "savanna": dict(n="Savanna", p=.36, burn=2, h=.34, wind=1.1, dry=.12, wet=.02, c="#b5a84a", tc="#7c7a2f", land="hills", rel=.4, forest=6, scat=1, rk=2, feat="", d="Flat golden plains with lone scattered trees."),
    "prairie": dict(n="Tallgrass prairie", p=.42, burn=3, h=.55, wind=1.15, dry=.08, wet=.04, c="#8aab3a", tc="#4f7d36", land="hills", rel=.55, forest=3, rk=2, feat="", d="Gently rolling tallgrass with few trees."),
    "steppe": dict(n="Dry steppe", p=.26, burn=1, h=.14, wind=1, dry=.15, wet=.01, c="#b59f62", tc="#6b6a3a", land="hills", rel=.6, forest=0, rk=.92, feat="gullies", d="Dry open ground cut by sandy gullies."),
    "chaparral": dict(n="Dry brush / chaparral", p=.60, burn=4, h=.75, wind=1.3, dry=.2, wet=.01, c="#6f7d3a", tc="#445a26", land="mountain", rel=1.1, forest=28, rk=.85, feat="", d="Steep, rugged slopes thick with shrubs."),
    "wetland": dict(n="Wet meadow", p=.14, burn=1, h=.3, wind=.8, dry=.02, wet=.3, c="#4d9a6a", tc="#2f6b45", land="hills", rel=.25, forest=15, rk=2, feat="ponds", d="Low flat meadow with ponds that stop fire."),
    "tundra": dict(n="Tundra grass", p=.10, burn=1, h=.10, wind=.9, dry=.02, wet=.15, c="#8a9a78", tc="#56705a", land="mountain", rel=.7, forest=2, rk=.75, feat="snow", d="Bare uplands with snow patches and rock."),
}
IGN = {
    "lightning": dict(n="Lightning strike", int=1, d="One ignition point, normal intensity."),
    "campfire": dict(n="Campfire spark", int=.75, d="One point, weaker and slower to establish."),
    "arson": dict(n="Arson line", int=1.15, d="A 16-cell line set across the wind."),
    "storm": dict(n="Dry lightning cluster", int=1, d="Seven separate strikes around the click."),
    "ember": dict(n="Wind-driven ember fire", int=1.25, d="Intense, throws embers downwind."),
}
WEATHER = {
    "dry_hot": dict(n="Dry & hot", humidity=20, temp=34, rain=0, sky1="#9fb7c9", sky2="#dfe8ee", note="Dry, hot air drives fast flame growth and ember lift."),
    "normal": dict(n="Normal", humidity=45, temp=26, rain=0, sky1="#a7bfd4", sky2="#e9f0f4", note="Balanced conditions keep fire spread moderate and steady."),
    "cloudy": dict(n="Cloudy", humidity=60, temp=22, rain=0, sky1="#8ca0b3", sky2="#dfe7ee", note="Cloud cover cools the ground and slows drying."),
    "rainy": dict(n="Rainy", humidity=78, temp=20, rain=18, sky1="#7f96a9", sky2="#d5dee6", note="Moisture and rain suppress flame front growth and spotting."),
    "storm": dict(n="Storm", humidity=82, temp=18, rain=30, sky1="#6f7d90", sky2="#c7d0d7", note="Heavy rain and cool air sharply reduce fire intensity."),
}
LANDS = {"flat": "Flat plain", "hills": "Rolling hills", "mountain": "Mountain range", "canyon": "Steep canyon"}

NB = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
NBA = [math.atan2(dx, -dz) for dx, dz in NB]
BX, BZ = -N / 2 + 8, N / 2 - 8  # crew base

DEFAULTS = dict(biome="grassland", crews=5, deer=20, land="hills", forest=12, ign="lightning",
                wd=90, ws=25, rate=1.0, speed=6, weather="dry_hot", humidity=20, temp=34, rain=0,
                paused=False, seed=42, newseed=True)


# =====================================================================================
# Small helpers
# =====================================================================================
def rnd(x):
    """JS Math.round"""
    return int(math.floor(x + .5))


def hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def rgb_to_hsl(rgb):
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    mx, mn = rgb.max(1), rgb.min(1)
    l = (mx + mn) / 2
    d = mx - mn
    den = np.where(l > .5, 2 - mx - mn, mx + mn)
    s = np.where(d == 0, 0, d / np.where(den == 0, 1, den))
    dd = np.where(d == 0, 1, d)
    h = np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4)) / 6
    h = np.where(d == 0, 0, h)
    return h, s, l


def hsl_to_rgb(h, s, l):
    a = s * np.minimum(l, 1 - l)

    def f(n):
        k = (n + h * 12) % 12
        return l - a * np.maximum(-1, np.minimum(np.minimum(k - 3, 9 - k), 1))

    return np.stack([f(0), f(8), f(4)], axis=1)


def offset_l(rgb, dl):
    """THREE.Color.offsetHSL(0, 0, dl) (vectorised)"""
    h, s, l = rgb_to_hsl(rgb)
    return hsl_to_rgb(h, s, np.clip(l + dl, 0, 1))


def to_u8(rgb):
    return np.clip(rgb * 255, 0, 255).astype(np.uint8)


def weather_of(P):
    preset = WEATHER.get(P.weather, WEATHER["normal"])
    hum, tmp, rain = P.humidity, P.temp, P.rain
    return dict(humidity=hum, temp=tmp, rain=rain,
                spread=max(.18, 1.2 - hum / 140 - rain / 80),
                ember=max(.2, 1 - hum / 140 - rain / 70),
                note=preset["note"])


def cloud_level(P):
    return max(0, P.humidity - 40) / 60 + (1 if P.weather in ("cloudy", "rainy", "storm") else 0)


# =====================================================================================
# Simulation
# =====================================================================================
class Sim:
    def __init__(self):
        self.seed = 1.0
        self.seed_value = 0
        self.rng = random.Random(0)
        self.nprng = np.random.default_rng(0)
        self.maxE = 0.0
        self.step = 0
        self.out = False
        self.FA, self.crew, self.deer, self.embers = [], [], [], []
        self.last_t = time.time()
        self.acc = 0.0
        self.mini_key = 0
        self.fx_sig = None
        self.clouds, self.rain = [], []
        self.run, self.result, self.history = None, None, []

    # ---------------------------------------------------------------- terrain
    def noise(self, x, z, s):
        fx, fz = np.asarray(x, float) / s, np.asarray(z, float) / s
        ix, iz = np.floor(fx), np.floor(fz)
        sm = lambda t: t * t * (3 - 2 * t)
        sx, sz = sm(fx - ix), sm(fz - iz)

        def h(a, b):
            n = np.sin(a * 127.1 + b * 311.7 + self.seed) * 43758.5453
            return n - np.floor(n)

        return (h(ix, iz) * (1 - sx) + h(ix + 1, iz) * sx) * (1 - sz) + \
               (h(ix, iz + 1) * (1 - sx) + h(ix + 1, iz + 1) * sx) * sz

    def bt(self, j):
        return self.b["burn"] + 1 + (2 if self.forest[j] else (1 if self.fuel[j] > 1.5 else 0))

    @staticmethod
    def pct(a, f):
        a = np.sort(a.ravel())
        return a[min(len(a) - 1, int(math.floor(len(a) * f)))]

    def build_terrain(self, P, seed=0):
        # one seed drives terrain + every random decision of the run => identical runs are reproducible
        self.seed_value = seed
        self.rng = random.Random(seed)
        self.nprng = np.random.default_rng(seed)
        b = BIOMES[P.biome]
        self.b, self.biome = b, P.biome
        T, R = P.land, K * b["rel"]
        self.seed = self.rng.random() * 1000
        xs, zs = np.meshgrid(np.arange(N), np.arange(N))  # arrays indexed [z, x]
        xs, zs = xs.astype(float), zs.astype(float)
        v = self.noise(xs, zs, 14 * K) * .6 + self.noise(xs, zs, 6 * K) * .3 + self.noise(xs, zs, 3 * K) * .1
        dx, dz = xs / N - .5, zs / N - .5
        if T == "hills":
            h = v * 7
        elif T == "mountain":
            h = (np.exp(-(dx * dx + dz * dz) * 9) * .75 + np.exp(-((dx + dz * .6) * 5) ** 2) * .55 + v * .5) * 15
        elif T == "canyon":
            d = np.abs(dx + (self.noise(0, zs, 9 * K) - .5) * .35)
            h = (np.minimum(1, d * 3.4) * .95 + v * .3) * 12
        else:
            h = np.zeros((N, N))
        elev = (h * R).ravel()
        fv = (self.noise(xs + 57, zs + 91, (1.5 if b.get("scat") else 6) * K) * .75 + self.noise(xs, zs, 2.5 * K) * .25).ravel()
        fv2 = self.noise(xs + 200, zs + 300, 8 * K).ravel()
        self.maxE = maxE = float(elev.max())
        fuel = np.ones(N * N)
        tint = np.zeros(N * N, dtype=np.int8)

        def blob(frac, mult, t):
            k = int(math.floor(N * N * frac / 4))
            for _ in range(k):
                cx, cz, r = int(self.rng.random() * N), int(self.rng.random() * N), self.rng.random() * 2
                for z in range(-2, 3):
                    for x in range(-2, 3):
                        X, Z = cx + x, cz + z
                        if 0 <= X < N and 0 <= Z < N and x * x + z * z <= r * r + .5:
                            fuel[Z * N + X] = mult
                            tint[Z * N + X] = t

        blob(b["dry"], 1.8, 1)
        blob(b["wet"], .2, 2)

        # biome ground features: 4 water, 5 snow, 6 sandy gully
        if b["feat"] == "ponds":
            t = self.pct(fv2, .14)
            pond = fv2 <= t
            tint[pond] = 4
            elev[pond] = 0
            fuel[pond] = 0
            elev[~pond] += .6
        if b["feat"] == "snow":
            t = self.pct(fv2, .7)
            m = (fv2 >= t) & (elev > maxE * .3)
            tint[m] = 5
            fuel[m] = .08
        if b["feat"] == "gullies":
            g = np.abs(self.noise(xs, zs, 12 * K).ravel() - .5) < .035
            tint[g] = 6
            fuel[g] = .3
            elev[g] = np.maximum(0, elev[g] - 1.2 * K)

        thr = self.pct(fv, 1 - P.forest / 100) if P.forest > 0 else 9
        forest = np.zeros(N * N, dtype=np.int8)
        water = tint >= 4
        fm = (~water) & (fv >= thr) & ((elev < maxE * .8) | (b["rk"] > 1))
        forest[fm] = 1
        fuel[fm] *= 1.35
        rock = (~water) & (maxE > 0) & (elev > maxE * b["rk"])
        tint[rock] = 3
        fuel[rock] *= .35
        forest[rock] = 0
        r1, r2 = self.nprng.random(N * N), self.nprng.random(N * N)
        hgt = np.where(forest == 1, (1.3 if b.get("scat") else 1.6) + r1 * .7,
                       np.where(tint == 3, .1, b["h"] * np.where(tint == 2, .8, 1) * (.8 + r2 * .4)))
        hgt = np.where(water, np.where(tint == 4, .05, .06), hgt)

        self.elev_np, self.hgt_np, self.tint_np, self.forest_np = elev, hgt, tint, forest
        self.elev2 = elev.reshape(N, N)
        self.elev, self.fuel, self.forest = elev.tolist(), fuel.tolist(), forest.tolist()
        self.tint, self.hgt = tint.tolist(), hgt.tolist()
        self.st = [0] * (N * N)
        self.load = [self.bt(i) for i in range(N * N)]
        self.FA = []
        self.step = 0
        self.out = False
        self.acc = 0.0
        self.spawn_agents(P)
        self.mini_key += 1
        self.minimap = None
        self.run, self.result = None, None

    # ---------------------------------------------------------------- run tracking / results
    def _start_run(self, P):
        s = np.asarray(self.st)
        F = self.forest_np == 1
        self.result = None
        self.run = dict(start=self.step, peak=0, peak_step=0, spots=0,
                        burnt0=int((s == 2).sum()), trees0=int(((s == 2) & F).sum()),
                        crew0=sum(a["dead"] for a in self.crew), deer0=sum(a["dead"] for a in self.deer),
                        cond=dict(Biome=BIOMES[P.biome]["n"], Landscape=LANDS[P.land], Ignition=IGN[P.ign]["n"],
                                  Wind=f"{P.wind} km/h @ {P.dir}\u00b0", Weather=WEATHER[P.weather]["n"],
                                  Humidity=f"{P.humidity}%", Temp=f"{P.temp}\u00b0C", Rain=f"{P.rain} mm/h"))

    def _track(self):
        r = self.run
        if r and not r.get("done"):
            f = self.st.count(1)
            if f > r["peak"]:
                r["peak"], r["peak_step"] = f, self.step - r["start"]

    def finalize_run(self):
        """called once when the fire has burned out; stores the run's results"""
        r = self.run
        if not r or r.get("done"):
            return
        r["done"] = True
        if r["peak"] == 0:  # nothing ever caught fire (e.g. ignited on water/snow)
            self.result = None
            return
        s = np.asarray(self.st)
        F = self.forest_np == 1
        trees_total = int(F.sum())
        res = {"Run": len(self.history) + 1, "Seed": self.seed_value, **r["cond"],
               "Duration (steps)": self.step - r["start"],
               "Peak burning cells": r["peak"], "Peak at step": r["peak_step"],
               "Area burnt (%)": round((int((s == 2).sum()) - r["burnt0"]) / N / N * 100, 1),
               "Forest lost (%)": round((int(((s == 2) & F).sum()) - r["trees0"]) / trees_total * 100, 1) if trees_total else 0.0,
               "Spot fires from embers": r["spots"],
               "Crews lost": sum(a["dead"] for a in self.crew) - r["crew0"],
               "Wildlife lost": sum(a["dead"] for a in self.deer) - r["deer0"]}
        self.result = res
        self.history.append(res)

    # ---------------------------------------------------------------- ignition
    def spawn_fire(self, x, z, I, hd):
        c = z * N + x
        self.st[c] = 1
        self.load[c] = self.bt(c)
        self.FA.append(dict(c=c, x=x - N / 2 + .5 + (self.rng.random() - .5) * .5,
                            z=z - N / 2 + .5 + (self.rng.random() - .5) * .5, I=I, age=0, hd=hd, dead=False))

    def ignite(self, cx, cz, P):
        a = math.radians(P.dir)
        wx, wz = math.sin(a), -math.cos(a)
        pts = []
        if P.ign == "arson":
            for i in range(int(-8 * K), int(8 * K)):
                pts.append((rnd(cx - wz * i), rnd(cz + wx * i)))
        elif P.ign == "storm":
            for _ in range(7):
                pts.append((rnd(cx + (self.rng.random() - .5) * 16 * K), rnd(cz + (self.rng.random() - .5) * 16 * K)))
        else:
            pts.append((cx, cz))
        for x, z in pts:
            if 0 <= x < N and 0 <= z < N and self.st[z * N + x] == 0 and self.fuel[z * N + x] > 0:
                if self.run is None or self.run.get("done"):
                    self._start_run(P)
                self.spawn_fire(x, z, 1, a)
        if self.run is None or self.run.get("done"):
            self._start_run(P)
        self.out = False
        self._track()

    # ---------------------------------------------------------------- fire agents
    def tick(self, P):
        b, g = self.b, IGN[P.ign]
        a = math.radians(P.dir)
        wx, wz, w = math.sin(a), -math.cos(a), P.wind
        W = weather_of(P)
        hum, rain = W["humidity"], W["rain"]
        mm = max(.18, 1.2 - hum / 140 - rain / 80)
        tmul = 1 + max(0, (P.temp or 25) - 25) * .025
        st, fuel, load, elev = self.st, self.fuel, self.load, self.elev
        FA = self.FA
        rand = self.rng.random
        for k in range(len(FA)):
            f = FA[k]
            i = f["c"]
            if st[i] != 1:
                f["dead"] = True
                continue
            f["I"] += (min(2, .7 + .3 * fuel[i] * g["int"]) - f["I"]) * .5
            if rain > 0:
                f["I"] *= max(.4, 1 - rain / 90)
            if hum > 55:
                f["I"] *= max(.2, 1 - hum / 180)
            load[i] -= f["I"]
            if load[i] <= 0:
                st[i] = 2
                f["dead"] = True
                continue
            f["age"] += 1
            x, z = i % N, i // N
            hk, bd = 0, 9
            for q in range(8):
                d = abs(math.atan2(math.sin(NBA[q] - f["hd"]), math.cos(NBA[q] - f["hd"])))
                if d < bd:
                    bd, hk = d, q
            for _ in range(max(1, rnd(8 * f["I"]))):
                dx, dz = NB[hk if rand() < .35 else int(rand() * 8)]
                X, Z = x + dx, z + dz
                if X < 0 or X >= N or Z < 0 or Z >= N:
                    continue
                j = Z * N + X
                if st[j]:
                    continue
                ln = math.hypot(dx, dz)
                al = (dx * wx + dz * wz) / ln
                slope = max(-1.2, min(1.2, (elev[j] - elev[i]) / ln))
                p = (b["p"] * fuel[j] * g["int"] * P.rate * mm * tmul * (.7 if ln > 1 else 1)
                     * math.exp(.045 * w * b["wind"] * al) * math.exp(1.8 * slope))
                if rand() < min(1, p):
                    c = math.atan2(dx, -dz)
                    st[j] = 1
                    load[j] = self.bt(j)
                    FA.append(dict(c=j, x=X - N / 2 + .5 + (rand() - .5) * .5, z=Z - N / 2 + .5 + (rand() - .5) * .5,
                                   I=.8 * f["I"], age=0, hd=c, dead=False))
            sp = (.03 if P.ign == "ember" else .004) * (w / 40) * f["I"] * max(.15, W["ember"])
            if rand() < sp and len(self.embers) < 250:
                self.embers.append(dict(x=f["x"], z=f["z"], t=0, T=3 + int(rand() * (3 + w / 10))))
        self.FA = [f for f in FA if not f["dead"]]
        self.step += 1
        self.agents_tick(P)
        self._track()

    # ---------------------------------------------------------------- other agents
    def gy(self, x, z):
        fx = max(0, min(N - 1.001, x + N / 2 - .5))
        fz = max(0, min(N - 1.001, z + N / 2 - .5))
        ix, iz = int(fx), int(fz)
        ux, uz = fx - ix, fz - iz
        e = self.elev2
        return float((e[iz, ix] * (1 - ux) + e[iz, ix + 1] * ux) * (1 - uz) + (e[iz + 1, ix] * (1 - ux) + e[iz + 1, ix + 1] * ux) * uz)

    @staticmethod
    def cell_of(x, z):
        cx, cz = int(math.floor(x + N / 2)), int(math.floor(z + N / 2))
        return -1 if cx < 0 or cx >= N or cz < 0 or cz >= N else cz * N + cx

    def spawn_agents(self, P):
        self.wet2 = [0] * (N * N)
        self.embers, self.crew, self.deer = [], [], []
        for i in range(P.crews):
            x, z = BX + (i % 4) * 1.3, BZ - (i // 4) * 1.3
            self.crew.append(dict(x=x, z=z, px=x, pz=z, state="standby", water=100, wait=0, dead=False))
        for _ in range(P.deer):
            t = 0
            while True:
                x, z = (self.rng.random() - .5) * (N - 8), (self.rng.random() - .5) * (N - 8)
                t += 1
                c = self.cell_of(x, z)
                if not (c >= 0 and self.tint[c] >= 4 and t < 60):
                    break
            self.deer.append(dict(x=x, z=z, px=x, pz=z, h=self.rng.random() * 6.28, state="graze", dead=False))

    def walk(self, a, dx, dz, sp):
        l = math.hypot(dx, dz) or 1
        dx, dz = dx / l, dz / l
        k = max(.35, 1 - max(0, (self.gy(a["x"] + dx * sp, a["z"] + dz * sp) - self.gy(a["x"], a["z"])) / sp) * .6)  # slower uphill
        a["x"] = max(-N / 2 + 2, min(N / 2 - 2, a["x"] + dx * sp * k))
        a["z"] = max(-N / 2 + 2, min(N / 2 - 2, a["z"] + dz * sp * k))
        a["h"] = math.atan2(dx, dz)

    def agents_tick(self, P):
        st, fuel, rand = self.st, self.fuel, self.rng.random
        live = np.nonzero(np.asarray(st) == 1)[0]
        lx, lz = live % N - N / 2 + .5, live // N - N / 2 + .5
        a = math.radians(P.dir)
        wx, wz = math.sin(a), -math.cos(a)

        # embers: drift downwind, land, maybe start a spot fire
        for e in self.embers:
            e["t"] += 1
            v = 1.2 + P.wind / 9
            e["x"] += wx * v + (rand() - .5) * 1.4
            e["z"] += wz * v + (rand() - .5) * 1.4
            if e["t"] >= e["T"]:
                e["done"] = True
                c = self.cell_of(e["x"], e["z"])
                if c >= 0 and st[c] == 0 and rand() < .5 * fuel[c]:
                    self.spawn_fire(c % N, c // N, 1, rand() * 6.28)
                    if self.run and not self.run.get("done"):
                        self.run["spots"] += 1
        self.embers = [e for e in self.embers if not e.get("done")]

        # wildlife: graze, flee the nearest fire, die if overrun
        for d in self.deer:
            if d["dead"]:
                continue
            d["px"], d["pz"] = d["x"], d["z"]
            c = self.cell_of(d["x"], d["z"])
            if c >= 0 and st[c] == 1 and rand() < .5:
                d["dead"] = True
                continue
            nd, nx, nz = 1e9, 0, 0
            if live.size:
                q = (d["x"] - lx) ** 2 + (d["z"] - lz) ** 2
                m = int(q.argmin())
                nd, nx, nz = float(q[m]), d["x"] - lx[m], d["z"] - lz[m]
            if math.sqrt(nd) < 16:
                d["state"] = "flee"
                self.walk(d, nx + (rand() - .5) * .6, nz + (rand() - .5) * .6, 1.8)
            else:
                d["state"] = "graze"
                d["h"] += (rand() - .5) * .8
                self.walk(d, math.sin(d["h"]), math.cos(d["h"]), .25)

        # crews: respond, suppress, wet firebreaks, retreat if unsafe, return to refill
        for f in self.crew:
            if f["dead"]:
                continue
            f["px"], f["pz"] = f["x"], f["z"]
            c = self.cell_of(f["x"], f["z"])
            if c >= 0 and st[c] == 1 and rand() < .35:
                f["dead"] = True
                continue
            near, nd, ni = 0, 1e9, -1
            if live.size:
                q = (lx - f["x"]) ** 2 + (lz - f["z"]) ** 2
                near = int((q < 6).sum())
                ni = int(q.argmin())
                nd = float(q[ni])
            home = math.hypot(BX - f["x"], BZ - f["z"])
            if f["state"] == "refill":
                f["wait"] -= 1
                if f["wait"] <= 0:
                    f["water"] = 100
                    f["state"] = "standby"
            elif f["water"] < 10:
                f["state"] = "return"
                self.walk(f, BX - f["x"], BZ - f["z"], 1.2)
                if home < 3:
                    f["state"] = "refill"
                    f["wait"] = 4
            elif ni < 0:
                f["state"] = "standby"
                if home > 3:
                    self.walk(f, BX - f["x"], BZ - f["z"], 1.2)
            elif near >= 4:
                f["state"] = "retreat"
                self.walk(f, f["x"] - lx[ni], f["z"] - lz[ni], 1.6)
            elif math.sqrt(nd) > 2.6:
                f["state"] = "deploy"
                self.walk(f, lx[ni] - f["x"], lz[ni] - f["z"], 1.6)
            else:
                f["state"] = "suppress"
                n = 0
                for idx in range(live.size):
                    if n >= 3:
                        break
                    dx, dz = lx[idx] - f["x"], lz[idx] - f["z"]
                    if dx * dx + dz * dz <= 9:
                        st[int(live[idx])] = 2
                        f["water"] -= 6
                        n += 1
                c0 = self.cell_of(f["x"], f["z"])
                cx, cz = c0 % N, c0 // N
                for dz in range(-3, 4):
                    for dx in range(-3, 4):
                        X, Z = cx + dx, cz + dz
                        if X < 0 or X >= N or Z < 0 or Z >= N:
                            continue
                        j = Z * N + X
                        if st[j] == 0 and not self.wet2[j]:
                            self.wet2[j] = 1
                            fuel[j] *= .15
                            f["water"] -= .4

    # ---------------------------------------------------------------- stats
    def stats(self):
        s = np.asarray(self.st)
        fire = int((s == 1).sum())
        burnt = int((s == 2).sum())
        return dict(step=self.step, fire=fire, burnt=burnt / N / N * 100,
                    crew=f"{sum(a['dead'] for a in self.crew)}/{len(self.crew)}",
                    deer=f"{sum(a['dead'] for a in self.deer)}/{len(self.deer)}",
                    emb=len(self.embers))

    # ---------------------------------------------------------------- weather FX
    def sync_fx(self, P):
        sig = (P.weather, P.humidity, P.rain)
        if sig == self.fx_sig:
            return
        self.fx_sig = sig
        half = (N - 1) / 2 - 6
        cl = cloud_level(P)
        self.clouds = []
        for _ in range(min(18, max(5, rnd(cl * 8)))):
            puffs = [((j - 2) * 4.5 + random.random() * 2, random.random() * 2.5, (random.random() - .5) * 5) for j in range(5)]
            self.clouds.append(dict(x=(random.random() - .5) * half * 2, y=28 + random.random() * 18,
                                    z=(random.random() - .5) * half * 2, speed=.15 + random.random() * .18, puffs=puffs))
        self.rain = []
        for _ in range(max(0, min(500, rnd(P.rain * 18)))):
            self.rain.append(dict(x=(random.random() - .5) * half * 2, y=18 + random.random() * 50,
                                  z=(random.random() - .5) * half * 2, speed=8 + random.random() * 16 + P.rain * .7))

    def update_fx(self, P, t_ms, frames):
        half = (N - 1) / 2 - 6
        for c in self.clouds:
            c["x"] += c["speed"] * .1 * frames
            if c["x"] > half:
                c["x"] = -half
            c["z"] += math.sin(t_ms * .0005 + c["x"]) * .08 * frames
            c["z"] = max(-half, min(half, c["z"]))
            c["y"] += math.sin(t_ms * .00045 + c["x"]) * .02 * frames
        for d in self.rain:
            d["y"] -= d["speed"] * .08 * frames
            d["x"] += math.sin((d["y"] + t_ms * .03) * .2) * .07 * frames
            if d["y"] < 0 or abs(d["x"]) > half or abs(d["z"]) > half:
                d["y"] = 45 + random.random() * 20
                d["x"] = (random.random() - .5) * half * 2
                d["z"] = (random.random() - .5) * half * 2


# =====================================================================================
# 3D rendering (Plotly replaces Three.js)
# =====================================================================================
_ii, _jj = np.meshgrid(np.arange(N - 1), np.arange(N - 1))
_a = (_jj * N + _ii).ravel()
TRI_I = np.concatenate([_a, _a + 1])
TRI_J = np.concatenate([_a + 1, _a + N + 1])
TRI_K = np.concatenate([_a + N, _a + N])
GX = (np.arange(N * N) % N - N / 2 + .5).astype(float)
GZ = (np.arange(N * N) // N - N / 2 + .5).astype(float)
C_DRY, C_WET, C_ROCK = hex_rgb("#d9c64a"), hex_rgb("#2f86c4"), hex_rgb("#8b8f92")


def cell_colors(sim, stt, wet2):
    b = sim.b
    n = N * N
    tint, F = sim.tint_np, sim.forest_np.astype(bool)
    hgt, elev = sim.hgt_np, sim.elev_np
    idx = np.arange(n)
    base = np.tile(hex_rgb(b["c"]), (n, 1))
    col = base.copy()
    col[F] *= .55
    m = (~F) & (tint == 1); col[m] = base[m] + (C_DRY - base[m]) * .6
    m = (~F) & (tint == 2); col[m] = base[m] + (C_WET - base[m]) * .45
    col[(~F) & (tint == 3)] = C_ROCK
    col[(~F) & (tint == 4)] = hex_rgb("#2a78b5")
    col[(~F) & (tint == 5)] = hex_rgb("#eef3f6")
    col[(~F) & (tint == 6)] = hex_rgb("#cdb98a")
    w = wet2 == 1
    col[w] = col[w] + (C_WET - col[w]) * .35
    dl = (hgt * 7 % .1) * .5 - .025 + (elev / (sim.maxE or 1)) * .06
    col = offset_l(col, dl)
    burning = np.tile(hex_rgb("#7a2a10"), (n, 1))
    burnt = offset_l(np.tile(hex_rgb("#2b2624"), (n, 1)), (idx * 37 % 10) / 300)
    col = np.where((stt == 1)[:, None], burning, np.where((stt == 2)[:, None], burnt, col))
    return col


def pyramids(cx, cz, y0, ax, az, ay, r, rot, col):
    """one 3-sided pyramid (cone stand-in) per row; returns plotly-space mesh arrays"""
    n = len(cx)
    ang = rot[:, None] + np.array([0, 2.0944, 4.18879])[None, :]
    bx = cx[:, None] + r[:, None] * np.cos(ang)
    bz = cz[:, None] + r[:, None] * np.sin(ang)
    X = np.concatenate([bx, ax[:, None]], 1).ravel()
    Zs = np.concatenate([bz, az[:, None]], 1).ravel()
    Y = np.concatenate([np.repeat(y0[:, None], 3, 1), ay[:, None]], 1).ravel()
    base = np.arange(n) * 4
    faces = [(0, 1, 3), (1, 2, 3), (2, 0, 3), (0, 2, 1)]
    I = np.concatenate([base + f[0] for f in faces])
    J = np.concatenate([base + f[1] for f in faces])
    Kk = np.concatenate([base + f[2] for f in faces])
    return X, -Zs, Y, I, J, Kk, to_u8(np.repeat(col, 4, axis=0))


def empty_mesh(**kw):
    return go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], **kw)


def build_figure(sim, P, t_ms):
    b = sim.b
    stt = np.asarray(sim.st)
    wet2 = np.asarray(sim.wet2)
    hgt, elev, F, tint = sim.hgt_np, sim.elev_np, sim.forest_np.astype(bool), sim.tint_np
    traces = []

    # ---- terrain surface
    col = cell_colors(sim, stt, wet2)
    y = np.where(stt == 0, elev + np.where(F | (tint >= 4), 0, hgt * .6) + np.where(tint == 4, hgt, 0),
                 np.where(stt == 1, elev + np.where(F, 0, hgt * .3), elev + .03))
    traces.append(go.Mesh3d(x=GX, y=-GZ, z=y, i=TRI_I, j=TRI_J, k=TRI_K, vertexcolor=to_u8(col),
                            flatshading=False, hoverinfo="skip",
                            lighting=dict(ambient=.62, diffuse=.75, specular=.03, roughness=.95, fresnel=0),
                            lightposition=dict(x=-2000, y=-2500, z=4000)))

    # ---- trees
    fi = np.nonzero(F)[0]
    if fi.size:
        s = stt[fi]
        th = np.where(s == 2, hgt[fi] * .7, hgt[fi])
        w = np.where(s == 2, .3, .9 + (fi % 5) * .05)
        tc = np.tile(hex_rgb(b["tc"]), (fi.size, 1))
        tc = offset_l(tc, ((fi % 5) - 2) * .015)
        tc = np.where((s == 1)[:, None], hex_rgb("#8a3513"), np.where((s == 2)[:, None], hex_rgb("#151312"), tc))
        e0 = elev[fi] + .1
        X, Y, Z, I, J, Kk, vc = pyramids(GX[fi], GZ[fi], e0, GX[fi], GZ[fi], e0 + th, .45 * w, np.zeros(fi.size), tc)
        traces.append(go.Mesh3d(x=X, y=Y, z=Z, i=I, j=J, k=Kk, vertexcolor=vc, flatshading=True, hoverinfo="skip",
                                lighting=dict(ambient=.6, diffuse=.8, specular=0)))
    else:
        traces.append(empty_mesh())

    # ---- flames (fire agents)
    FA = sim.FA
    if FA:
        c = np.array([f["c"] for f in FA])
        fx = np.array([f["x"] for f in FA])
        fz = np.array([f["z"] for f in FA])
        I_ = np.array([f["I"] for f in FA])
        a = math.radians(P.dir)
        wx, wz = math.sin(a), -math.cos(a)
        lean = min(.9, P.wind / 70)
        fh = (1 + hgt[c] * 1.6) * (.7 + .6 * np.abs(np.sin(t_ms * .008 + c * 1.7))) * (.45 + .55 * I_)
        y0 = elev[c] + hgt[c] * .6
        r = .42 * (.9 + .3 * np.sin(t_ms * .01 + c))
        bxs, bzs = fx + wx * lean * .3, fz + wz * lean * .3
        hue = .02 + .07 * np.minimum(1, I_ / 1.6) + .02 * np.abs(np.sin(t_ms * .012 + c * 2.1))
        fc = hsl_to_rgb(hue, np.ones_like(hue), np.full_like(hue, .5))
        X, Y, Z, I, J, Kk, vc = pyramids(bxs, bzs, y0, bxs + wx * lean * fh * .6, bzs + wz * lean * fh * .6, y0 + fh, r,
                                         t_ms * .002 + c, fc)
        traces.append(go.Mesh3d(x=X, y=Y, z=Z, i=I, j=J, k=Kk, vertexcolor=vc, flatshading=True, hoverinfo="skip",
                                lighting=dict(ambient=1, diffuse=0, specular=0)))
    else:
        traces.append(empty_mesh())

    # ---- crews
    crew_col = dict(suppress="#4fd1ff", retreat="#ff3b3b", **{"return": "#ffffff"}, refill="#7aa2ff")
    cr = [f for f in sim.crew if not f["dead"]]
    traces.append(go.Scatter3d(x=[f["x"] for f in cr], y=[-f["z"] for f in cr],
                               z=[sim.gy(f["x"], f["z"]) + 1.6 for f in cr], mode="markers", hoverinfo="skip",
                               marker=dict(size=7, symbol="diamond", color=[crew_col.get(f["state"], "#ffd400") for f in cr],
                                           line=dict(color="#222", width=1)), name="Crews"))
    # ---- wildlife
    dr = [d for d in sim.deer if not d["dead"]]
    traces.append(go.Scatter3d(x=[d["x"] for d in dr], y=[-d["z"] for d in dr],
                               z=[sim.gy(d["x"], d["z"]) + .8 for d in dr], mode="markers", hoverinfo="skip",
                               marker=dict(size=4, color=["#e8b070" if d["state"] == "flee" else "#8a5a30" for d in dr],
                                           line=dict(color="#3b2410", width=1)), name="Wildlife"))
    # ---- embers
    traces.append(go.Scatter3d(x=[e["x"] for e in sim.embers], y=[-e["z"] for e in sim.embers],
                               z=[sim.gy(e["x"], e["z"]) + 2 + math.sin(e["t"] / e["T"] * math.pi) * 5 for e in sim.embers],
                               mode="markers", hoverinfo="skip", marker=dict(size=3, color="#ffb347"), name="Embers"))
    # ---- crew base (blue box)
    bz0 = sim.gy(BX, BZ) + .3
    bx = np.array([-1, 1, 1, -1, -1, 1, 1, -1]) * 1.75 + BX
    by = -(np.array([-1, -1, 1, 1, -1, -1, 1, 1]) * 1.75 + BZ)
    bzz = np.array([0, 0, 0, 0, 1, 1, 1, 1]) * .5 + bz0 - .25
    traces.append(go.Mesh3d(x=bx, y=by, z=bzz, alphahull=0, color="#2f6bd8", hoverinfo="skip", flatshading=True))
    traces.append(go.Scatter3d(x=[BX], y=[-BZ], z=[bz0 + 2.5], mode="text", text=["Base"], hoverinfo="skip",
                               textfont=dict(size=11, color="#2f6bd8")))

    # ---- wind arrow
    if P.wind > 0:
        a = math.radians(P.dir)
        L = (3 + P.wind / 8) * K
        dxp, dyp = math.sin(a), math.cos(a)  # plotly y = -sim z
        o = (0, 0, sim.maxE + 10 * K)
        tip = (o[0] + dxp * L, o[1] + dyp * L, o[2])
        traces.append(go.Scatter3d(x=[o[0], tip[0]], y=[o[1], tip[1]], z=[o[2], o[2]], mode="lines",
                                   line=dict(color="#ffaa33", width=7), hoverinfo="skip"))
        traces.append(go.Cone(x=[tip[0]], y=[tip[1]], z=[tip[2]], u=[dxp], v=[dyp], w=[0], anchor="tip",
                              sizemode="absolute", sizeref=2.4 * K, showscale=False,
                              colorscale=[[0, "#ffaa33"], [1, "#ffaa33"]], hoverinfo="skip"))

    # ---- clouds & rain
    if cloud_level(P) > .2 and sim.clouds:
        px, py, pz = [], [], []
        for c in sim.clouds:
            for ox, oy, oz in c["puffs"]:
                px.append(c["x"] + ox); py.append(-(c["z"] + oz)); pz.append(c["y"] + oy)
        traces.append(go.Scatter3d(x=px, y=py, z=pz, mode="markers", hoverinfo="skip",
                                   marker=dict(size=34, color="#f2f5f7", opacity=.45, line=dict(width=0))))
    if P.rain > .1 and sim.rain:
        rx, ry, rz = [], [], []
        for d in sim.rain:
            rx += [d["x"], d["x"], None]; ry += [-d["z"]] * 2 + [None]; rz += [d["y"], d["y"] - 2.2, None]
        traces.append(go.Scatter3d(x=rx, y=ry, z=rz, mode="lines", hoverinfo="skip",
                                   line=dict(color="#9ad7ff", width=2)))

    zmax = max(sim.maxE + 25, 70)
    th, ph, rad = .7, 1.0, 1.9
    fig = go.Figure(traces)
    ax = dict(visible=False, showbackground=False)
    fig.update_layout(
        height=700, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, uirevision="cam",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        scene=dict(aspectmode="data", bgcolor="rgba(0,0,0,0)",
                   xaxis=dict(range=[-N / 2, N / 2], **ax), yaxis=dict(range=[-N / 2, N / 2], **ax),
                   zaxis=dict(range=[-1, zmax], **ax),
                   camera=dict(eye=dict(x=rad * math.sin(ph) * math.sin(th), y=-rad * math.sin(ph) * math.cos(th),
                                        z=rad * math.cos(ph) * .8 - .1),
                               center=dict(x=0, y=0, z=-.22), up=dict(x=0, y=0, z=1)),
                   uirevision="cam"))
    return fig


def build_minimap(sim):
    col = to_u8(cell_colors(sim, np.zeros(N * N, dtype=int), np.zeros(N * N, dtype=int)))
    colors = [f"rgb({r},{g},{b})" for r, g, b in col]
    fig = go.Figure(go.Scatter(x=GX + N / 2 - .5, y=-(GZ + N / 2 - .5), mode="markers", hoverinfo="none",
                               marker=dict(symbol="square", size=3, color=colors)))
    fig.update_layout(height=290, margin=dict(l=0, r=0, t=0, b=0), dragmode="select", showlegend=False,
                      xaxis=dict(visible=False, range=[-1, N], constrain="domain"),
                      yaxis=dict(visible=False, range=[-N, 1], scaleanchor="x"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


# =====================================================================================
# Streamlit app
# =====================================================================================
st.set_page_config(page_title="3D Wildfire Simulator", page_icon="🔥", layout="wide")
ss = st.session_state
for k, v in DEFAULTS.items():
    ss.setdefault(k, v)


def params():
    return SimpleNamespace(biome=ss.biome, crews=ss.crews, deer=ss.deer, land=ss.land, forest=ss.forest, ign=ss.ign,
                           dir=ss.wd, wind=ss.ws, rate=ss.rate, speed=ss.speed, weather=ss.weather,
                           humidity=ss.humidity, temp=ss.temp, rain=ss.rain, paused=ss.paused)


def sim_obj():
    if "sim" not in ss:
        ss.sim = Sim()
        rebuild()
    return ss.sim


def rebuild(force_keep=False):
    if "sim" not in ss:
        ss.sim = Sim()
    if ss.newseed and not force_keep:
        ss.seed = random.randint(0, 999999)
    P = params()
    ss.sim.build_terrain(P, int(ss.seed))
    ss.sim.ignite(N // 2, N // 2, P)


# --- callbacks (same behaviour as the HTML onchange handlers)
def on_biome():
    B = BIOMES[ss.biome]
    ss.land, ss.forest = B["land"], B["forest"]
    rebuild()


def on_weather():
    w = WEATHER[ss.weather]
    ss.humidity, ss.temp, ss.rain = w["humidity"], w["temp"], w["rain"]


def on_agents():
    ss.sim.spawn_agents(params())


def on_toggle_pause():
    ss.paused = not ss.paused


def on_ignite_center():
    ss.sim.ignite(N // 2, N // 2, params())


sim = sim_obj()
P = params()
Wt = WEATHER[P.weather]

st.markdown(f"""
<style>
div[data-testid="stPlotlyChart"].sky, .sky-wrap div[data-testid="stPlotlyChart"] {{
  background: linear-gradient({Wt['sky1']}, {Wt['sky2']}); border-radius: 10px;}}
.hud-compass {{width:46px;height:46px;border:1px solid #8886;border-radius:50%;position:relative;margin:4px auto}}
.hud-compass i {{position:absolute;left:50%;top:50%;width:2px;height:18px;background:#c2410c;
  transform-origin:50% 100%;transform:translate(-50%,-100%) rotate({P.dir}deg)}}
.hud-compass i:after {{content:"";position:absolute;top:-4px;left:-4px;border:5px solid transparent;
  border-bottom:7px solid #c2410c;border-top:0}}
.hud-compass u {{position:absolute;top:-1px;left:50%;transform:translate(-50%,-110%);font:10px/1 sans-serif;text-decoration:none;opacity:.7}}
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ control panel
with st.sidebar:
    st.markdown("## Wildfire simulator")
    st.caption("Click the terrain map to ignite, orbit/zoom the 3D view with the mouse. "
               "Fire fronts, crews, wildlife and embers are all agents.")

    st.selectbox("Grass biome", list(BIOMES), format_func=lambda k: BIOMES[k]["n"], key="biome", on_change=on_biome)
    B = BIOMES[ss.biome]
    st.caption(f"{B['d']} Base spread {B['p']:.2f}, burns {B['burn']} step{'s' if B['burn'] > 1 else ''}, "
               f"wind sensitivity {B['wind']}x.")
    st.selectbox("Landscape", list(LANDS), format_func=lambda k: LANDS[k], key="land", on_change=rebuild)
    st.slider("Forest cover", 0, 60, key="forest", format="%d%%", on_change=rebuild)
    st.caption("Fire runs faster uphill and slower downhill. Trees burn longer and hotter than grass.")
    st.slider("Fire crews", 0, 12, key="crews", on_change=on_agents)
    st.slider("Wildlife", 0, 40, key="deer", on_change=on_agents)
    st.caption("Crews leave the blue base, put out flames and wet firebreaks, then refill. Wildlife flees the fire.")

    st.selectbox("Ignition type", list(IGN), format_func=lambda k: IGN[k]["n"], key="ign")
    st.caption(f"{IGN[ss.ign]['d']} Intensity {IGN[ss.ign]['int']}x.")
    st.slider("Wind blowing toward", 0, 359, key="wd", format="%d°")
    st.caption(["N", "NE", "E", "SE", "S", "SW", "W", "NW"][rnd(ss.wd / 45) % 8] + " direction")
    st.slider("Wind speed", 0, 80, key="ws", format="%d km/h")
    st.selectbox("Weather", list(WEATHER), format_func=lambda k: WEATHER[k]["n"], key="weather", on_change=on_weather)
    st.slider("Humidity", 0, 100, key="humidity", format="%d%%")
    st.slider("Temperature", 5, 45, key="temp", format="%d°C")
    st.slider("Rainfall", 0, 40, key="rain", format="%d mm/h")
    st.caption(f"{Wt['note']} Humidity {ss.humidity}% · Temp {ss.temp}°C · Rain {ss.rain} mm/h.")
    st.slider("Fire spread rate", .5, 2.0, step=.05, key="rate", format="%.2fx")
    st.slider("Playback speed", 1, 30, key="speed", format="%d steps/s")

    c1, c2 = st.columns(2)
    c1.button("Ignite at center", type="primary", on_click=on_ignite_center, width="stretch")
    c2.button("Resume" if ss.paused else "Pause", on_click=on_toggle_pause, width="stretch")
    st.button("New terrain", on_click=rebuild, width="stretch")
    st.number_input("Seed (terrain + fire randomness)", 0, 999999, step=1, key="seed",
                    on_change=rebuild, kwargs=dict(force_keep=True))
    st.checkbox("New random seed on each new terrain", key="newseed")
    st.caption("Same seed + same settings + New terrain = the exact same run again.")

    st.markdown("**Terrain map: click the ground to ignite**")
    if sim.minimap is None:
        sim.minimap = build_minimap(sim)
    ev = st.plotly_chart(sim.minimap, key=f"mini_{sim.mini_key}", on_select="rerun", selection_mode="points",
                         config=dict(displayModeBar=False), width="stretch")
    pts = (ev or {}).get("selection", {}).get("points", []) if ev else []
    if pts:
        ids = [p["point_index"] for p in pts if "point_index" in p]
        if ids:
            cx = int(round(np.mean([i % N for i in ids])))
            cz = int(round(np.mean([i // N for i in ids])))
            sim.ignite(cx, cz, P)
            sim.mini_key += 1  # fresh chart key => selection resets so the same spot can be clicked again
            st.rerun()

# ------------------------------------------------------------------ live view (fragment)
sim.sync_fx(P)
fx_active = P.rain > .1 or cloud_level(P) > .2
active = (not P.paused and not sim.out) or fx_active


def show_results(sim):
    """results of the latest finished run + history of all runs this session"""
    r = sim.result
    if r and sim.out:
        st.subheader(f"Run {r['Run']} results")
        st.caption(f"{r['Biome']} · {r['Landscape']} · {r['Ignition']} · wind {r['Wind']} · {r['Weather']} "
                   f"({r['Humidity']} humidity, {r['Temp']}, {r['Rain']})")
        row1 = st.columns(4)
        row1[0].metric("Area burnt", f"{r['Area burnt (%)']}%")
        row1[1].metric("Forest lost", f"{r['Forest lost (%)']}%")
        row1[2].metric("Duration", f"{r['Duration (steps)']} steps")
        row1[3].metric("Peak burning cells", r["Peak burning cells"], f"at step {r['Peak at step']}", delta_color="off")
        row2 = st.columns(4)
        row2[0].metric("Spot fires from embers", r["Spot fires from embers"])
        row2[1].metric("Crews lost", r["Crews lost"])
        row2[2].metric("Wildlife lost", r["Wildlife lost"])
    if sim.history:
        with st.expander(f"Run history ({len(sim.history)})", expanded=bool(r and sim.out and len(sim.history) > 1)):
            st.dataframe(sim.history, hide_index=True, width="stretch")
            hdr = list(sim.history[0])
            csv = "\n".join([",".join(hdr)] + [",".join(f'"{h[k]}"' for k in hdr) for h in sim.history])
            st.download_button("Download results (CSV)", csv, "wildfire_runs.csv", "text/csv", key="dl_runs")


def live_view():
    P = params()
    sim = ss.sim
    now = time.time()
    dt = min(now - sim.last_t, 1.5)
    sim.last_t = now
    sim.sync_fx(P)

    if not P.paused and not sim.out:
        sim.acc += dt
        iv = 1 / P.speed
        n = min(60, int(sim.acc // iv))
        sim.acc -= n * iv
        for _ in range(n):
            sim.tick(P)

    s = sim.stats()
    if not s["fire"] and sim.step and not sim.embers:
        newly_out = not sim.out
        sim.out = True
        sim.finalize_run()
        if newly_out and not fx_active:
            st.rerun()  # stop the refresh loop once the fire is out
    sim.update_fx(P, now * 1000, dt * 60)

    cols = st.columns([1, 1, 1, 1, 1, 1, .8])
    for col, (lab, val) in zip(cols, [("Step", s["step"]), ("Fire agents", s["fire"]), ("Burnt", f"{s['burnt']:.1f}%"),
                                       ("Crews down", s["crew"]), ("Wildlife lost", s["deer"]), ("Embers", s["emb"])]):
        col.metric(lab, val)
    cols[6].markdown('<div class="hud-compass"><u>N</u><i></i></div>', unsafe_allow_html=True)

    st.markdown('<div class="sky-wrap">', unsafe_allow_html=True)
    fig = build_figure(sim, P, now * 1000)
    st.plotly_chart(fig, key="sim3d", config=dict(displayModeBar=False, scrollZoom=True), width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Fire spreading" if s["fire"] else (
        "Fire burned out. Click the terrain map to ignite again." if sim.step else "Click the terrain map to start a fire"))

    show_results(sim)



# =====================================================================================
# Batch experiments (headless runs, several repetitions per scenario)
# =====================================================================================
METRICS = ["Area burnt (%)", "Forest lost (%)", "Duration (steps)", "Peak burning cells",
           "Spot fires from embers", "Crews lost", "Wildlife lost"]
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]
COLORS = ["#c2410c", "#2563eb", "#16a34a", "#9333ea", "#ca8a04", "#0891b2", "#be123c", "#4b5563"]
SC_COLS = ["Scenario", "Biome", "Landscape", "Forest %", "Wind km/h", "Wind dir \u00b0", "Humidity %", "Temp \u00b0C",
           "Rain mm/h", "Ignition", "Crews", "Wildlife", "Spread rate"]


def run_headless(P, seed, max_steps):
    """one complete run without UI; returns (metrics dict, burning-cells-per-step list)"""
    s = Sim()
    s.build_terrain(P, seed)
    s.ignite(N // 2, N // 2, P)
    fire = [s.st.count(1)]
    while s.step < max_steps:
        s.tick(P)
        f = s.st.count(1)
        fire.append(f)
        if f == 0 and not s.embers:
            break
    capped = bool(s.st.count(1) or s.embers)
    s.finalize_run()
    r = s.result or {m: 0 for m in METRICS}
    out = {m: r[m] for m in METRICS}
    out["Ignited"] = s.result is not None
    out["Hit step cap"] = capped
    out["Seed"] = seed
    return out, fire


def scen_params(row):
    return SimpleNamespace(biome=row["Biome"], crews=int(row["Crews"]), deer=int(row["Wildlife"]), land=row["Landscape"],
                           forest=int(row["Forest %"]), ign=row["Ignition"], dir=int(row["Wind dir \u00b0"]),
                           wind=int(row["Wind km/h"]), rate=float(row["Spread rate"]), speed=6, weather="normal",
                           humidity=int(row["Humidity %"]), temp=int(row["Temp \u00b0C"]), rain=int(row["Rain mm/h"]),
                           paused=False)


def default_scenarios():
    base = dict(Biome=ss.biome, Landscape=ss.land, **{"Forest %": ss.forest, "Wind dir \u00b0": ss.wd,
                "Humidity %": ss.humidity, "Temp \u00b0C": ss.temp, "Rain mm/h": ss.rain}, Ignition=ss.ign,
                Crews=ss.crews, Wildlife=ss.deer, **{"Spread rate": ss.rate})
    rows = [dict(Scenario=n, **{"Wind km/h": w}, **base) for n, w in
            [("A: light wind", 5), ("B: moderate wind", 30), ("C: strong wind", 60)]]
    return pd.DataFrame(rows)[SC_COLS]


def ci95(x):
    n = len(x)
    if n < 2:
        return 0.0
    t = T975[n - 2] if n - 1 <= len(T975) else 1.96
    return float(t * np.std(x, ddof=1) / math.sqrt(n))


def experiments_tab():
    st.markdown("### Batch experiments")
    st.caption("Define scenarios (edit the table, add or delete rows), run each one several times with different "
               "seeds, and compare the results. Run *r* of every scenario uses seed = base seed + r, so all scenarios "
               "face the same set of terrains and differences come from the parameters you changed. "
               "Ignition is at the centre of the map. Crews, wildlife, embers and weather rules are the same as in the live view.")
    if "exp_df" not in ss:
        ss.exp_df, ss.exp_key = default_scenarios(), 0
    c1, c2 = st.columns([5, 1])
    c1.markdown("**Scenarios** (change any parameter between rows to design your experiment)")
    if c2.button("Reset from sidebar", help="Rebuild the three default scenarios from the current sidebar settings"):
        ss.exp_df, ss.exp_key = default_scenarios(), ss.exp_key + 1
    cfg = {"Biome": st.column_config.SelectboxColumn(options=list(BIOMES), required=True),
           "Landscape": st.column_config.SelectboxColumn(options=list(LANDS), required=True),
           "Ignition": st.column_config.SelectboxColumn(options=list(IGN), required=True),
           "Forest %": st.column_config.NumberColumn(min_value=0, max_value=60, step=1),
           "Wind km/h": st.column_config.NumberColumn(min_value=0, max_value=80, step=1),
           "Wind dir \u00b0": st.column_config.NumberColumn(min_value=0, max_value=359, step=1),
           "Humidity %": st.column_config.NumberColumn(min_value=0, max_value=100, step=1),
           "Temp \u00b0C": st.column_config.NumberColumn(min_value=5, max_value=45, step=1),
           "Rain mm/h": st.column_config.NumberColumn(min_value=0, max_value=40, step=1),
           "Crews": st.column_config.NumberColumn(min_value=0, max_value=12, step=1),
           "Wildlife": st.column_config.NumberColumn(min_value=0, max_value=40, step=1),
           "Spread rate": st.column_config.NumberColumn(min_value=.5, max_value=2.0, step=.05)}
    edited = st.data_editor(ss.exp_df, num_rows="dynamic", hide_index=True, column_config=cfg, width="stretch",
                            key=f"exp_editor_{ss.exp_key}")
    c1, c2, c3 = st.columns(3)
    runs = c1.slider("Runs per scenario", 2, 50, 10, key="exp_runs_n")
    base_seed = c2.number_input("Base seed", 0, 999999, 1000, step=1, key="exp_seed")
    max_steps = c3.slider("Max steps per run", 100, 1000, 600, step=50, key="exp_max")

    if st.button("Run experiments", type="primary", key="run_exp"):
        defaults = default_scenarios().iloc[1].to_dict()
        df = edited.copy()
        df = df[df["Scenario"].notna() & (df["Scenario"].astype(str).str.strip() != "")]
        for col in SC_COLS[1:]:
            df[col] = df[col].fillna(defaults[col])
        if df.empty:
            st.warning("Add at least one scenario with a name.")
        else:
            names, rows, curves = [], [], {}
            total, done = len(df) * runs, 0
            prog = st.progress(0.0, text="Starting...")
            for _, row in df.iterrows():
                name = str(row["Scenario"]).strip()
                while name in names:
                    name += "'"
                names.append(name)
                P = scen_params(row)
                for r in range(runs):
                    res, fire = run_headless(P, int(base_seed) + r, int(max_steps))
                    rows.append({"Scenario": name, "Run": r + 1, **res})
                    curves.setdefault(name, []).append(fire)
                    done += 1
                    prog.progress(done / total, text=f"{name}: run {r + 1}/{runs}  ({done}/{total})")
            prog.empty()
            ss.exp_runs, ss.exp_curves, ss.exp_order = pd.DataFrame(rows), curves, names
            ss.exp_params = df.assign(Scenario=names).reset_index(drop=True)
            ss.exp_meta = dict(runs=runs, base_seed=int(base_seed), max_steps=int(max_steps))

    if "exp_runs" not in ss:
        st.info("Set up your scenarios and press **Run experiments**.")
        return
    runs_df, order, meta = ss.exp_runs, ss.exp_order, ss.exp_meta
    st.divider()
    st.markdown(f"### Results  \u00b7  {meta['runs']} runs per scenario, seeds {meta['base_seed']}\u2013"
                f"{meta['base_seed'] + meta['runs'] - 1}")
    if runs_df["Hit step cap"].any():
        st.warning(f"{int(runs_df['Hit step cap'].sum())} run(s) were still burning at the step cap; "
                   "raise 'Max steps per run' for complete results.")
    if (~runs_df["Ignited"]).any():
        st.warning(f"{int((~runs_df['Ignited']).sum())} run(s) never ignited (centre cell was water, snow or unburnable); "
                   "they count as zero.")

    # summary table: mean +/- SD
    summ = []
    for n in order:
        d = runs_df[runs_df["Scenario"] == n]
        row = {"Scenario": n, "Runs": len(d)}
        for m in METRICS:
            sd = d[m].std(ddof=1) if len(d) > 1 else 0.0
            row[m] = f"{d[m].mean():.1f} \u00b1 {sd:.1f}"
        summ.append(row)
    summ_df = pd.DataFrame(summ)
    st.markdown("**Summary (mean \u00b1 standard deviation)**")
    st.dataframe(summ_df, hide_index=True, width="stretch")

    metric = st.selectbox("Metric to analyse", METRICS, key="exp_metric")
    det = []
    for n in order:
        x = runs_df.loc[runs_df["Scenario"] == n, metric].to_numpy(float)
        det.append({"Scenario": n, "n": len(x), "Mean": round(x.mean(), 2),
                    "SD": round(float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, 2),
                    "Min": round(x.min(), 2), "Median": round(float(np.median(x)), 2), "Max": round(x.max(), 2),
                    "95% CI \u00b1": round(ci95(x), 2)})
    det_df = pd.DataFrame(det)
    st.markdown(f"**Variability of '{metric}'**")
    st.dataframe(det_df, hide_index=True, width="stretch")

    g1, g2 = st.columns(2)
    bar = go.Figure(go.Bar(x=det_df["Scenario"], y=det_df["Mean"], error_y=dict(type="data", array=det_df["SD"]),
                           marker_color=COLORS[:len(order)]))
    bar.update_layout(title=f"Mean {metric} (error bars = \u00b11 SD)", height=380, margin=dict(t=50, b=20), showlegend=False)
    g1.plotly_chart(bar, key="exp_bar", width="stretch")
    box = go.Figure([go.Box(y=runs_df.loc[runs_df["Scenario"] == n, metric], name=n, boxpoints="all", jitter=.4,
                            marker_color=COLORS[i % len(COLORS)]) for i, n in enumerate(order)])
    box.update_layout(title=f"Spread of {metric} across runs", height=380, margin=dict(t=50, b=20), showlegend=False)
    g2.plotly_chart(box, key="exp_box", width="stretch")

    cur = go.Figure()
    for i, n in enumerate(order):
        L = max(len(c) for c in ss.exp_curves[n])
        A = np.array([c + [0] * (L - len(c)) for c in ss.exp_curves[n]], float)
        mu, sd, x = A.mean(0), A.std(0), np.arange(L)
        col = COLORS[i % len(COLORS)]
        rgb = ",".join(str(int(col[j:j + 2], 16)) for j in (1, 3, 5))
        cur.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[mu + sd, (mu - sd).clip(0)[::-1]], fill="toself",
                                 fillcolor=f"rgba({rgb},.15)", line=dict(width=0), hoverinfo="skip", showlegend=False))
        cur.add_trace(go.Scatter(x=x, y=mu, name=n, line=dict(color=col, width=2.5)))
    cur.update_layout(title="Burning cells over time (mean, band = \u00b11 SD)", xaxis_title="Simulation step",
                      yaxis_title="Burning cells", height=400, margin=dict(t=50, b=20))
    st.plotly_chart(cur, key="exp_curve", width="stretch")

    with st.expander("Scenario parameters used"):
        st.dataframe(ss.exp_params, hide_index=True, width="stretch")
    with st.expander("All individual runs"):
        st.dataframe(runs_df, hide_index=True, width="stretch")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download all runs (CSV)", runs_df.to_csv(index=False), "experiment_runs.csv", "text/csv", key="dl_a")
    d2.download_button("Download summary (CSV)", summ_df.to_csv(index=False), "experiment_summary.csv", "text/csv", key="dl_b")
    d3.download_button("Download scenario table (CSV)", ss.exp_params.to_csv(index=False), "experiment_scenarios.csv",
                       "text/csv", key="dl_c")

tab_live, tab_exp = st.tabs(["Live simulation", "Experiments"])
with tab_live:
    st.fragment(run_every=0.6 if active else None)(live_view)()
with tab_exp:
    experiments_tab()
