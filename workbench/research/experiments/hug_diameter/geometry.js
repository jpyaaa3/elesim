// Executed after the manifest-pinned mapper functions. All q units are total degrees.
const {diameter: D, mu, operation, points, step} = INPUT;
const roll = -90;
const stages = ["in_domain", "contact", "quadrant", "friction", "self_clear",
                "final_clear", "preparation_clear"];
const counts = Array(stages.length).fill(0);

// A q can have two different object centres. Count each q once at the last
// stage reached by any candidate, but return every passing centre separately.
function solve([q3, q4]) {
    if (!(q3 < 0 && q4 < 0 && q3 >= -180 && q4 >= -180)) return [];
    const m = model(q3, q4, D, roll);
    let reached = 0, polys, blocked;
    const hits = [];
    for (const c of m.candidates) {
        reached = Math.max(reached, 1);
        if (c.x > 0 || c.y < 0 || Math.hypot(c.x, c.y) > 500) continue;
        reached = Math.max(reached, 2);
        if (!Number.isFinite(c.mu) || c.mu > mu) continue;
        reached = Math.max(reached, 3);
        if (!polys) {
            polys = collisionGeometry(q3, q4);
            blocked = selfCollision(polys);
        }
        if (blocked) continue;
        reached = Math.max(reached, 4);
        if (finalObjectCollision(polys, c, D, roll)) continue;
        reached = Math.max(reached, 5);
        if (preparationCollision(c, D)) continue;
        const prep = preparationReport(c, D);
        if (prep.blocked) continue;
        reached = 6;
        // First contact is on the continuous arc approximating nodes 1..5.
        // For tip/heel the projection on the side tangent extends beyond the face.
        const center = [-c.x, c.y - 144.5];
        const normal = m.K && mul(sub(center, m.K), 1 / m.a);
        hits.push({q_deg: [q3, q4], xy_mm: [c.x, c.y], mu_min: c.mu,
            feature: c.kind, root: c.branch, preparation_passed: true,
            preparation_gap_mm: prep.minimum_gap_mm,
            preparation_margin_mm: prep.minimum_gap_mm - prep.required_clearance_mm,
            proximal_arc_index: normal ? 5 * Math.atan2(normal[1], normal[0]) / joint(q3).q : null,
            terminal_s_mm: dot(sub(center, m.G), m.t)});
    }
    for (let i = 0; i <= reached; ++i) ++counts[i];
    return hits.sort((a, b) => a.mu_min - b.mu_min);
}

function diagnose(point) {
    const before = counts.slice();
    const solutions = solve(point);
    // The first stage with no passing root is the bottleneck for this q.
    const rejected = stages.find((_, i) => before[i] === counts[i]);
    return {solutions, failed_stage: rejected ?? null};
}

// The mapper stops at a 1e-7 mm equation residual. Near a tangent this
// can produce several numerical copies of a single inverse. Take two local
// secant steps on the same forward root before checking its q limits and CAD.
function refine(x, y, h) {
    let {q3, q4, c} = h;
    for (let i = 0; i < 2 && Math.hypot(c.x - x, c.y - y) > 1e-10; ++i) {
        const at = q => model(q3, q, D, roll).candidates.find(
            r => r.kind === c.kind && r.branch === c.branch);
        const delta = 1e-6;
        const other = at(q4 + delta);
        if (!other) break;
        const dx = other.x - c.x, dy = other.y - c.y;
        const next = q4 + delta * ((x - c.x) * dx + (y - c.y) * dy) / (dx * dx + dy * dy);
        if (!(next >= -180 && next < 0)) break;
        const hit = at(next);
        if (!hit || Math.hypot(hit.x - x, hit.y - y) >= Math.hypot(c.x - x, c.y - y)) break;
        c = hit;
        q4 = next;
    }
    return q4;
}

function invert([x, y], seeds) {
    if (x > 0 || y < 0 || Math.hypot(x, y) > 500 || preparationCollision({x, y}, D)) return [];
    const hits = [];
    for (const seed of seeds) {
        const h = inverseContactPose(x, y, D, roll, seed);
        if (!h) continue;
        const duplicate = q => hits.some(c => c.feature === seed.kind &&
            c.root === seed.branch && Math.abs(c.q_deg[1] - q) < 1e-7);
        if (duplicate(h.q4)) continue;
        const q4 = refine(x, y, h);
        if (duplicate(q4)) continue;
        for (const row of solve([h.q3, q4])) {
            if (row.feature === seed.kind && row.root === seed.branch &&
                Math.hypot(row.xy_mm[0] - x, row.xy_mm[1] - y) < 1e-4) hits.push(row);
        }
    }
    return hits.sort((a, b) => a.mu_min - b.mu_min);
}

function scan() {
    const rows = [];
    const n = Math.round(180 / step);
    for (let i = 0; i < n; ++i) {
        for (let j = 0; j < n; ++j) {
            rows.push(...solve([-180 + (i + .5) * step, -180 + (j + .5) * step]));
        }
    }
    return {rows, stages: Object.fromEntries(stages.map((key, i) => [key, counts[i]]))};
}

// Keep disjoint q4 intervals distinct. Never bridge holes by spanning extrema.
function fibers(q3) {
    const valid = q4 => solve([q3, q4]).length > 0;
    function edge(inside, outside) {
        if (outside < -180) return inside;
        for (let i = 0; i < 24; ++i) {
            const mid = (inside + outside) / 2;
            if (valid(mid)) inside = mid;
            else outside = mid;
        }
        return inside;
    }
    const segments = [];
    let start = null;
    for (let i = 0; i <= Math.round(180 / step); ++i) {
        const q4 = -180 + i * step;
        if (valid(q4)) {
            if (start === null) start = q4;
        } else if (start !== null) {
            segments.push([edge(start, start - step), edge(q4 - step, q4)]);
            start = null;
        }
    }
    return segments;
}

if (operation === 'catalog') console.log(JSON.stringify(scan()));
else if (operation === 'inverse') console.log(JSON.stringify(points.map(p => invert(p, INPUT.seeds))));
else if (operation === 'forward') console.log(JSON.stringify(points.map(solve)));
else if (operation === 'diagnose') console.log(JSON.stringify(points.map(diagnose)));
else if (operation === 'fibers') console.log(JSON.stringify(points.map(fibers)));
else throw Error('Unknown mapper operation');
