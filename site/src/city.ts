// The made-up city: eight zones, a street grid, a kitchen and a door you can drag. Units are 100 to a kilometre.
// The zone comes from where the door is, the distance from the streets between the two pins.

type P = [number, number];
const ZONES: Record<string, { shape: P[]; label: P }> = {
  Northfield: { shape: [[-300, -300], [420, -300], [420, 0], [390, 270], [-300, 310]], label: [235, 130] },
  Hillcrest: { shape: [[420, -300], [820, -300], [820, 0], [760, 290], [580, 280], [390, 270], [420, 0]], label: [600, 105] },
  "Airport Park": { shape: [[820, -300], [1500, -300], [1500, 470], [1200, 440], [890, 400], [760, 290], [820, 0]], label: [985, 285] },
  Riverside: { shape: [[-300, 310], [390, 270], [370, 590], [0, 640], [-300, 660]], label: [225, 455] },
  "Old Town": { shape: [[390, 270], [580, 280], [560, 580], [370, 590]], label: [474, 372] },
  University: { shape: [[580, 280], [760, 290], [740, 570], [560, 580]], label: [668, 405] },
  Docklands: { shape: [[760, 290], [890, 400], [1200, 440], [1500, 470], [1500, 900], [1200, 840], [1050, 810], [850, 870], [760, 850], [740, 570]], label: [975, 645] },
  Harbour: { shape: [[-300, 660], [0, 640], [370, 590], [560, 580], [740, 570], [760, 850], [620, 820], [440, 880], [220, 830], [0, 860], [-300, 890]], label: [215, 740] },
};
const STEP = 30; // pins snap to every 300 m
const TURN = -9;

const inside = ([x, y]: P, shape: P[]) => {
  let hit = false;
  for (let i = 0, j = shape.length - 1; i < shape.length; j = i++) {
    const [ax, ay] = shape[i]!, [bx, by] = shape[j]!;
    if (ay > y !== by > y && x < ((bx - ax) * (y - ay)) / (by - ay) + ax) hit = !hit;
  }
  return hit;
};
export const zoneAt = (p: P) => Object.keys(ZONES).find((z) => inside(p, ZONES[z]!.shape));

export interface Trip { zone: string; km: number }

export function drawCity(svg: SVGSVGElement, start: { kitchen: P; door: P }, onChange: (t: Trip) => void) {
  const at = { kitchen: start.kitchen, door: start.door };
  const poly = (s: P[]) => s.map((p) => p.join(",")).join(" ");
  const lines = (vertical: boolean) => {
    let out = "";
    for (let i = -5; i < 26; i++) {
      const c = i * 60, major = i % 4 === 2;
      out += vertical ? `<path class="street${major ? " major" : ""}" d="M${c},-300V1300"/>` : `<path class="street${major ? " major" : ""}" d="M-300,${c}H1500"/>`;
    }
    return out;
  };
  svg.setAttribute("viewBox", "0 0 1200 960");
  svg.setAttribute("preserveAspectRatio", "xMidYMid slice");
  svg.innerHTML = `
    <defs>
      <clipPath id="land">${Object.values(ZONES).map((z) => `<polygon points="${poly(z.shape)}"/>`).join("")}</clipPath>
      <pattern id="rain" width="46" height="64" patternUnits="userSpaceOnUse" patternTransform="rotate(12)"><path d="M8,4v15M31,34v15" stroke="#3a6ea5" stroke-width="2.4" stroke-linecap="round"/></pattern>
    </defs>
    <rect class="sea" x="-400" y="-400" width="2000" height="1800"/>
    <g id="town" transform="rotate(${TURN} 600 480)">
      ${Object.entries(ZONES).map(([n, z]) => `<polygon class="zone" data-zone="${n}" points="${poly(z.shape)}"/>`).join("")}
      <path class="park" d="M455,30h120v90h-120zM30,390h90v150h-90zM630,480h60v60h-60zM210,150h120v60h-120zM870,480h120v60h-120z"/>
      <path class="river" d="M330,-300C360,-60 440,140 392,290S350,560 372,640S330,800 300,900"/>
      <g clip-path="url(#land)">${lines(true)}${lines(false)}</g>
      <g class="runway"><rect x="1010" y="60" width="44" height="190" rx="4"/><path d="M1032,72v166"/></g>
      <path class="route-edge"/><path class="route"/>
      ${Object.entries(ZONES).map(([n, z]) => `<text class="zone-name" data-zone="${n}" text-anchor="middle" transform="translate(${z.label}) rotate(${-TURN})">${n}</text>`).join("")}
      <circle class="courier" r="11"/>
      ${pin("kitchen", "Kitchen", '<path d="M-7,-9v7a4 4 0 0 0 8,0v-7M-3,-9V9M9,-9c-5,3 -5,9 0,10V9"/>')}
      ${pin("door", "Door", '<path d="M-10,1L0,-9L10,1M-7,-1V9H7V-1"/>')}
    </g>
    <rect class="rain" x="-100" y="-140" width="1400" height="1240" fill="url(#rain)"/>`;

  function pin(id: string, name: string, icon: string) {
    return `<g class="pin ${id}" data-pin="${id}" tabindex="0" role="slider" aria-label="${name}: drag, or use the arrow keys" aria-valuemin="0" aria-valuemax="12"><g class="up">
      <path class="drop" d="M0,0C-9,-16 -27,-27 -27,-48A27,27 0 1 1 27,-48C27,-27 9,-16 0,0Z"/><g class="glyph" transform="translate(0 -48)">${icon}</g>
      <text class="pin-name" y="24" text-anchor="middle">${name}</text></g></g>`;
  }
  const town = svg.querySelector<SVGGElement>("#town")!;
  const route = town.querySelector<SVGPathElement>(".route")!;
  const edge = town.querySelector<SVGPathElement>(".route-edge")!;
  const courier = town.querySelector<SVGCircleElement>(".courier")!;
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let run = 0;

  const place = (tell = true) => {
    const [kx, ky] = at.kitchen, [dx, dy] = at.door;
    const r = Math.min(14, Math.abs(dx - kx) / 2, Math.abs(dy - ky) / 2);
    // Along the avenue, round one corner, up the street.
    const d = r < 1 ? `M${kx},${ky}L${dx},${dy}` : `M${kx},${ky}H${dx - Math.sign(dx - kx) * r}Q${dx},${ky} ${dx},${ky + Math.sign(dy - ky) * r}V${dy}`;
    route.setAttribute("d", d);
    edge.setAttribute("d", d);
    for (const k of ["kitchen", "door"] as const) {
      const g = town.querySelector<SVGGElement>(`.pin.${k}`)!;
      g.setAttribute("transform", `translate(${at[k]})`);
      g.querySelector(".up")!.setAttribute("transform", `rotate(${-TURN})`);
    }
    const trip = { zone: zoneAt(at.door)!, km: Math.max(0.3, (Math.abs(dx - kx) + Math.abs(dy - ky)) / 100) };
    for (const z of town.querySelectorAll<SVGElement>("[data-zone]")) z.classList.toggle("on", z.dataset.zone === trip.zone);
    for (const p of town.querySelectorAll(".pin")) {
      p.setAttribute("aria-valuenow", trip.km.toFixed(1));
      p.setAttribute("aria-valuetext", `${trip.km.toFixed(1)} km, to ${trip.zone}`);
    }
    const mine = ++run, len = route.getTotalLength(), t0 = performance.now();
    const ride = (t: number) => {
      if (mine !== run || !courier.isConnected) return;
      const k = calm ? 0.5 : ((t - t0) / (len * 9)) % 1.25;
      const p = route.getPointAtLength(len * Math.min(1, k));
      courier.setAttribute("cx", String(p.x));
      courier.setAttribute("cy", String(p.y));
      if (!calm) requestAnimationFrame(ride);
    };
    requestAnimationFrame(ride);
    if (tell) onChange(trip);
  };
  /** Whether a pin may stand here: on land, in view, and not more than 12 km from the other one. */
  const allowed = (k: "kitchen" | "door", p: P) => {
    const o = at[k === "door" ? "kitchen" : "door"];
    const far = Math.abs(p[0] - o[0]) + Math.abs(p[1] - o[1]);
    const box = svg.getBoundingClientRect(), s = new DOMPoint(...p).matrixTransform(town.getScreenCTM()!);
    return !!zoneAt(p) && far >= STEP && far <= 1200 && s.x > box.left + 24 && s.x < box.right - 24 && s.y > box.top + 74 && s.y < box.bottom - 30;
  };
  const move = (k: "kitchen" | "door", p: P) => {
    if (!allowed(k, p) || (p[0] === at[k][0] && p[1] === at[k][1])) return;
    at[k] = p;
    place();
  };
  for (const g of town.querySelectorAll<SVGGElement>(".pin")) {
    const k = g.dataset.pin as "kitchen" | "door";
    g.addEventListener("pointerdown", (e) => { g.setPointerCapture(e.pointerId); g.classList.add("held"); e.preventDefault(); g.focus({ preventScroll: true }); });
    g.addEventListener("pointermove", (e) => {
      if (!g.hasPointerCapture(e.pointerId)) return;
      const p = new DOMPoint(e.clientX, e.clientY + 22).matrixTransform(town.getScreenCTM()!.inverse());
      move(k, [Math.round(p.x / STEP) * STEP, Math.round(p.y / STEP) * STEP]);
    });
    for (const end of ["pointerup", "pointercancel"]) g.addEventListener(end, () => g.classList.remove("held"));
    g.addEventListener("keydown", (e) => {
      const by = ({ ArrowLeft: [-STEP, 0], ArrowRight: [STEP, 0], ArrowUp: [0, -STEP], ArrowDown: [0, STEP] } as Record<string, P>)[e.key];
      if (!by) return;
      e.preventDefault();
      move(k, [at[k][0] + by[0], at[k][1] + by[1]]);
    });
  }
  place(false);
  return { rain: (on: boolean) => svg.classList.toggle("wet", on), at: () => ({ ...at }) };
}
