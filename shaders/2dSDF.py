import math
import random
import time as _pytime
from typing import List, Optional

from ursina import color, Ursina, Entity, camera, window, mouse
from ursina.shader import Shader
from ursina.vec2 import Vec2
from panda3d.core import Vec4

# 2D SDF playground shader (GLSL 460 core)
sdf2d_shader = Shader(
    language=Shader.GLSL,
    name='sdf2d_shader',
    vertex='''#version 460 core

uniform mat4 p3d_ModelViewProjectionMatrix;

layout(location=0) in vec4 vertex;
layout(location=4) in vec4 p3d_Color;
layout(location=8) in vec2 p3d_MultiTexCoord0;

out vec2 v_uv;
out vec4 v_color;

void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * vertex;
    v_uv = p3d_MultiTexCoord0;
    v_color = p3d_Color;
}
''',
    fragment='''#version 460 core

out vec4 fragment_color;

// Shadertoy-like uniforms
uniform vec2 iResolution;  // viewport resolution (in pixels)
uniform float iTime;       // shader playback time (in seconds)
uniform vec2 iMouse;       // mouse pixel coords (x,y)

// SDF shape arrays (driven by Ursina scene)
const int MAX_SHAPES = 64;
uniform int uShapeCount;
uniform int uShapeType[MAX_SHAPES]; // 0=circle,1=box,2=line,3=triangle
uniform vec4 uShapeData0[MAX_SHAPES]; // per-type payload A
uniform vec4 uShapeData1[MAX_SHAPES]; // per-type payload B
uniform int uShadowSteps; // number of steps (<=64)

// ------------------------------
// Combine distance field functions
// ------------------------------

float smoothMerge(float d1, float d2, float k)
{
    float h = clamp(0.5 + 0.5*(d2 - d1)/k, 0.0, 1.0);
    return mix(d2, d1, h) - k * h * (1.0-h);
}

float merge(float d1, float d2) { return min(d1, d2); }
float mergeExclude(float d1, float d2) { return min(max(-d1, d2), max(-d2, d1)); }
float substract(float d1, float d2) { return max(-d1, d2); }
float intersectDf(float d1, float d2) { return max(d1, d2); }

// smooth minimum utility retained but unused

// ------------------------------
// Distance field functions
// ------------------------------

float circleDist(vec2 p, float radius) { return length(p) - radius; }

float triangleDist(vec2 p, float radius)
{ return max(abs(p).x * 0.866025 + p.y * 0.5, -p.y) - radius * 0.5; }

float triangleDist(vec2 p, float width, float height)
{
    vec2 n = normalize(vec2(height, width / 2.0));
    return max(abs(p).x*n.x + p.y*n.y - (height*n.y), -p.y);
}

// (extra primitive functions removed for simplicity)

float boxDist(vec2 p, vec2 size, float radius)
{
    size -= vec2(radius);
    vec2 d = abs(p) - size;
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)) - radius;
}

float lineDist(vec2 p, vec2 start, vec2 end, float width)
{
    vec2 dir = start - end;
    float lngth = length(dir); dir /= lngth;
    vec2 proj = max(0.0, min(lngth, dot((start - p), dir))) * dir;
    return length( (start - p) - proj ) - (width * 0.5);
}

// ------------------------------
// Masks for drawing
// ------------------------------

float fillMask(float dist) { return clamp(-dist, 0.0, 1.0); }
float innerBorderMask(float dist, float width)
{
    float a1 = clamp(dist + width, 0.0, 1.0);
    float a2 = clamp(dist, 0.0, 1.0);
    return a1 - a2;
}
float outerBorderMask(float dist, float width)
{
    float a1 = clamp(dist, 0.0, 1.0);
    float a2 = clamp(dist - width, 0.0, 1.0);
    return a1 - a2;
}

// ------------------------------
// The scene
// ------------------------------

float shapeDist(int idx, vec2 p)
{
    int t = uShapeType[idx];
    if (t == 0) {
        // circle: data0 = (cx,cy,r,_) ; data1 unused
        vec2 c = uShapeData0[idx].xy;
        float r = uShapeData0[idx].z;
        return circleDist(p - c, r);
    } else if (t == 1) {
        // box: data0=(cx,cy,hx,hy) ; data1=(radius,cosA,sinA,bound)
        vec2 c = uShapeData0[idx].xy;
        vec2 hs = uShapeData0[idx].zw;
        float rad = uShapeData1[idx].x;
        float cA = uShapeData1[idx].y;
        float sA = uShapeData1[idx].z;
        vec2 d = p - c;
        vec2 lp = vec2(d.x * cA - d.y * sA, d.x * sA + d.y * cA);
        return boxDist(lp, hs, rad);
    } else if (t == 2) {
        // line: data0=(x1,y1,x2,y2) ; data1=(width,0,0,0)
        vec2 s = uShapeData0[idx].xy;
        vec2 e = uShapeData0[idx].zw;
        float w = uShapeData1[idx].x;
        return lineDist(p, s, e, w);
    } else if (t == 3) {
        // triangle: data0=(cx,cy,width,height); data1=(cosA,sinA,0,bound)
        vec2 c = uShapeData0[idx].xy;
        float w = uShapeData0[idx].z;
        float h = uShapeData0[idx].w;
        float cA = uShapeData1[idx].x;
        float sA = uShapeData1[idx].y;
        vec2 d = p - c;
        vec2 lp = vec2(d.x * cA - d.y * sA, d.x * sA + d.y * cA);
        return triangleDist(lp, w, h);
    }
    return 1e6;
}

float sceneDist(vec2 p)
{
    float m = 1e6;
    for (int i = 0; i < MAX_SHAPES; ++i) {
        if (i >= uShapeCount) break;
        float d = shapeDist(i, p);
        m = min(m, d);
    }
    return m;
}

float sceneSmooth(vec2 p, float r)
{
    // use 5 taps like reference for smoother AO
    float accum = sceneDist(p);
    accum += sceneDist(p + vec2(0.0, r));
    accum += sceneDist(p + vec2(0.0, -r));
    accum += sceneDist(p + vec2(r, 0.0));
    accum += sceneDist(p + vec2(-r, 0.0));
    return accum;
}

// ------------------------------
// Shadow and light
// ------------------------------

float shadow2D(vec2 p, vec2 pos, float radius)
{
    vec2 dir = normalize(pos - p);
    float dl = length(p - pos);

    float lf = radius * dl; // fraction of light visible
    float dt = 0.01;        // distance marched
    for (int i = 0; i < 64; ++i)
    {
        if (i >= uShadowSteps) break;
        float sd = sceneDist(p + dir * dt);
        if (sd < -radius) return 0.0; // full shadow early out
        lf = min(lf, sd / dt);
        dt += max(1.0, abs(sd));
        if (dt > dl) break;
    }
    lf = clamp((lf*dl + radius) / (2.0 * radius), 0.0, 1.0);
    return smoothstep(0.0, 1.0, lf);
}

float shadow2D_adaptive(vec2 p, vec2 pos, float radius, int steps)
{
    vec2 dir = normalize(pos - p);
    float dl = length(p - pos);

    float lf = radius * dl; // fraction of light visible
    float dt = max(0.01, radius * 0.2); // start a bit away based on source radius
    for (int i = 0; i < 64; ++i)
    {
        if (i >= steps) break;
        float sd = sceneDist(p + dir * dt);
        if (sd < -radius) return 0.0; // full shadow early out
        lf = min(lf, sd / dt);
        // clamp step to avoid too small increments far away and too large near geometry
        float inc = clamp(abs(sd), 0.5, 4.0);
        dt += inc;
        if (dt > dl) break;
    }
    lf = clamp((lf*dl + radius) / (2.0 * radius), 0.0, 1.0);
    return smoothstep(0.0, 1.0, lf);
}

vec4 drawLight(vec2 p, vec2 pos, vec4 color, float dist, float range, float radius)
{
    float ld = length(p - pos);
    if (ld > range) return vec4(0.0);
    float fall = (range - ld)/range; fall *= fall;
    float shad = shadow2D(p, pos, radius);
    float source = fillMask(circleDist(p - pos, radius));
    return (shad * fall + source) * color;
}

float luminance(vec4 col) { return dot(col.rgb, vec3(0.2126, 0.7152, 0.0722)); }
void setLuminance(inout vec4 col, float lum) { lum /= max(luminance(col), 1e-5); col *= lum; }

float AO(vec2 p, float dist, float radius, float intensity)
{
    float a = clamp(dist / radius, 0.0, 1.0) - 1.0;
    return 1.0 - (pow(abs(a), 5.0) + 1.0) * intensity + (1.0 - intensity);
}

void main() {
    vec2 fragCoord = gl_FragCoord.xy;
    vec2 p = fragCoord + vec2(0.5);
    vec2 c = iResolution * 0.5;

    float dist = sceneDist(p);

    vec2 light1Pos = iMouse;
    vec4 light1Col = vec4(0.75, 1.0, 0.5, 1.0); setLuminance(light1Col, 0.4);

    vec2 light2Pos = vec2(iResolution.x * (sin(iTime + 3.1415) + 1.2) / 2.4, 150.0);
    vec4 light2Col = vec4(1.0, 0.75, 0.5, 1.0); setLuminance(light2Col, 0.5);

    // gradient background
    vec4 col = vec4(0.5, 0.5, 0.5, 1.0) * (1.0 - length(c - p)/max(iResolution.x, 1.0));
    // grid modulation
    col *= clamp(min(mod(p.y, 10.0), mod(p.x, 10.0)), 0.9, 1.0);
    // ambient occlusion (fixed params)
    col *= AO(p, sceneSmooth(p, 10.0), 40.0, 0.4);
    // lights
    col += drawLight(p, light1Pos, light1Col, dist, 150.0, 6.0);
    col += drawLight(p, light2Pos, light2Col, dist, 200.0, 8.0);
    // shape fill
    col = mix(col, vec4(1.0, 0.4, 0.0, 1.0), fillMask(dist));
    // shape outline
    col = mix(col, vec4(0.1, 0.1, 0.1, 1.0), innerBorderMask(dist, 2.5));

    fragment_color = clamp(col, 0.0, 1.0);
}
''',
    default_input={
        'iResolution': Vec2(1280, 720),
        'iTime': 0.0,
        'iMouse': Vec2(0.0, 0.0),
    }
)

if __name__ == '__main__':

    # ------------------------------
    # Constants and helpers
    # ------------------------------
    MAX_SHAPES = 64
    SHAPE_SCALE = 2.5
    SHADOW_STEPS = 64
    SHAPE_COUNT = 8  # 在这里直接配置图形数量

    # --- Shape authoring using Ursina entities ---
    class SDFShape(Entity):
        """Ursina Entity as authoring handle for a single SDF primitive."""
        def __init__(self, stype: int, **kwargs):
            super().__init__(**kwargs)
            self.stype = stype  # 0=circle,1=box,2=line,3=triangle
            self.radius = kwargs.get('radius', 20)
            self.half_size = kwargs.get('half_size', Vec2(40, 30))
            self.p2 = kwargs.get('p2', Vec2(100, 100))
            self.width = kwargs.get('width', 8)
            self.size = kwargs.get('size', Vec2(80, 80))

        def screen_pos(self) -> Vec2:
            """Map ui-space position (-0.5..0.5) to pixels."""
            sz = Vec2(window.size[0], window.size[1])
            ar = sz.x / max(sz.y, 1e-6)
            return Vec2((self.x / ar + 0.5) * sz.x, (self.y + 0.5) * sz.y)

    def create_random_shapes(n: int, seed: Optional[int] = None) -> List[SDFShape]:
        if seed is not None:
            random.seed(seed)
        else:
            random.seed()
        out: List[SDFShape] = []
        for _ in range(n):
            st = random.choice([0, 1, 2, 3])
            u = random.uniform(-0.48, 0.48)
            v = random.uniform(-0.48, 0.48)
            if st == 0:
                r = random.uniform(10.0, 32.0)
                out.append(SDFShape(0, parent=camera.ui, x=u, y=v, radius=r))
            elif st == 1:
                hx = random.uniform(12.0, 28.0)
                hy = random.uniform(10.0, 26.0)
                ang = random.uniform(0.0, 360.0)
                b = SDFShape(1, parent=camera.ui, x=u, y=v, half_size=Vec2(hx, hy), rotation_z=ang)
                b.radius = random.uniform(0.0, 6.0)
                out.append(b)
            elif st == 2:
                w = random.uniform(3.0, 10.0)
                ln = SDFShape(2, parent=camera.ui, x=u, y=v, width=w)
                dx = random.uniform(-0.18, 0.18)
                dy = random.uniform(-0.18, 0.18)
                ln.p2 = Vec2(max(-0.49, min(0.49, u + dx)), max(-0.49, min(0.49, v + dy)))
                out.append(ln)
            else:
                sx = random.uniform(24.0, 50.0)
                sy = random.uniform(24.0, 50.0)
                ang = random.uniform(-180.0, 180.0)
                out.append(SDFShape(3, parent=camera.ui, x=u, y=v, size=Vec2(sx, sy), rotation_z=ang))
        return out

    class ShapeUniformCache:
        """Caches packed shape uniforms and window size."""
        def __init__(self):
            self.win = Vec2(-1, -1)
            self.types: Optional[List[int]] = None
            self.d0: Optional[List[Vec4]] = None
            self.d1: Optional[List[Vec4]] = None
            self.count: int = 0

        def rebuild(self, shapes: List[SDFShape], sz: Vec2):
            ar = sz.x / max(sz.y, 1e-6)
            types: List[int] = []
            d0: List[Vec4] = []
            d1: List[Vec4] = []
            for s in shapes[:MAX_SHAPES]:
                if s.stype == 0:
                    c = s.screen_pos()
                    r = getattr(s, '_radius_scaled', float(s.radius) * SHAPE_SCALE)
                    types.append(0)
                    d0.append(Vec4(c.x, c.y, r, 0.0))
                    d1.append(Vec4(0.0, 0.0, 0.0, float(r * 1.2)))
                elif s.stype == 1:
                    c = s.screen_pos()
                    hs = getattr(s, '_hs_scaled', s.half_size)
                    rad = getattr(s, '_corner_scaled', float(getattr(s, 'radius', 0.0)) * SHAPE_SCALE)
                    types.append(1)
                    d0.append(Vec4(c.x, c.y, float(hs.x), float(hs.y)))
                    diag = math.hypot(float(hs.x), float(hs.y))
                    cA = getattr(s, '_cos', math.cos(math.radians(getattr(s, 'rotation_z', 0.0))))
                    sA = getattr(s, '_sin', math.sin(math.radians(getattr(s, 'rotation_z', 0.0))))
                    d1.append(Vec4(float(rad), float(cA), float(sA), float(diag + rad)))
                elif s.stype == 2:
                    p1 = s.screen_pos()
                    p2_ui = s.p2
                    x = (p2_ui.x / ar + 0.5) * sz.x
                    y = (p2_ui.y + 0.5) * sz.y
                    p2p = Vec2(x, y)
                    types.append(2)
                    half_len = 0.5 * math.hypot(p1.x - p2p.x, p1.y - p2p.y)
                    w = getattr(s, '_width_scaled', float(s.width) * SHAPE_SCALE)
                    bound = math.hypot(half_len, 0.5 * w)
                    d0.append(Vec4(p1.x, p1.y, p2p.x, p2p.y))
                    d1.append(Vec4(float(w), 0.0, 0.0, float(bound)))
                elif s.stype == 3:
                    c = s.screen_pos()
                    szs = getattr(s, '_size_scaled', s.size)
                    types.append(3)
                    sx = float(szs.x)
                    sy = float(szs.y)
                    bound = 0.5 * math.hypot(sx, sy)
                    d0.append(Vec4(c.x, c.y, sx, sy))
                    cA = getattr(s, '_cos', math.cos(math.radians(getattr(s, 'rotation_z', 0.0))))
                    sA = getattr(s, '_sin', math.sin(math.radians(getattr(s, 'rotation_z', 0.0))))
                    d1.append(Vec4(float(cA), float(sA), 0.0, float(bound)))

            cnt = len(types)
            self.count = cnt
            self.types = types + [0] * (MAX_SHAPES - cnt)
            pad = [Vec4(0, 0, 0, 0)] * (MAX_SHAPES - cnt)
            self.d0 = d0 + pad
            self.d1 = d1 + pad
            self.win = Vec2(sz.x, sz.y)

    class SDFRenderer:
        """Encapsulates the Ursina entity, shapes, cache, and per-frame updates."""
        def __init__(self, shape_count: int = 8, seed: Optional[int] = None):
            # Fullscreen quad in UI space
            self.entity = Entity(model='quad', parent=camera.ui, scale=2, shader=sdf2d_shader, color=color.white)
            self.shapes: List[SDFShape] = create_random_shapes(shape_count, seed)
            self._precompute_shapes()
            self.cache = ShapeUniformCache()
            self.start_t = _pytime.time()
            # fixed shadow steps
            self.entity.set_shader_input('uShadowSteps', SHADOW_STEPS)

        def _precompute_shapes(self):
            for s in self.shapes:
                if s.stype == 0:
                    s._radius_scaled = float(s.radius) * SHAPE_SCALE
                elif s.stype == 1:
                    s._hs_scaled = Vec2(float(s.half_size.x) * SHAPE_SCALE, float(s.half_size.y) * SHAPE_SCALE)
                    s._corner_scaled = float(getattr(s, 'radius', 0.0)) * SHAPE_SCALE
                    _ang = float(math.radians(getattr(s, 'rotation_z', 0.0)))
                    s._cos = math.cos(_ang)
                    s._sin = math.sin(_ang)
                elif s.stype == 2:
                    s._width_scaled = float(s.width) * SHAPE_SCALE
                elif s.stype == 3:
                    s._size_scaled = Vec2(float(s.size.x) * SHAPE_SCALE, float(s.size.y) * SHAPE_SCALE)
                    _ang = float(math.radians(getattr(s, 'rotation_z', 0.0)))
                    s._cos = math.cos(_ang)
                    s._sin = math.sin(_ang)

        def _map_mouse(self, sz: Vec2) -> Vec2:
            ar = sz.x / max(sz.y, 1e-6)
            return Vec2((mouse.position[0] / ar + 0.5) * sz.x, (mouse.position[1] + 0.5) * sz.y)

        def update(self):
            sz = Vec2(window.size[0], window.size[1])
            t = _pytime.time() - self.start_t
            self.entity.set_shader_input('iResolution', sz)
            self.entity.set_shader_input('iTime', float(t))
            self.entity.set_shader_input('iMouse', self._map_mouse(sz))

            # Rebuild and upload shape arrays only on window size change
            if self.cache.win.x != sz.x or self.cache.win.y != sz.y:
                self.cache.rebuild(self.shapes, sz)
                self.entity.set_shader_input('uShapeCount', self.cache.count)
                self.entity.set_shader_input('uShapeType', self.cache.types)
                self.entity.set_shader_input('uShapeData0', self.cache.d0)
                self.entity.set_shader_input('uShapeData1', self.cache.d1)

    # ------------------------------
    # App bootstrap
    # ------------------------------
    app = Ursina()
    # 简单直接：使用上面的常量，顺便夹在合法范围内
    renderer = SDFRenderer(shape_count=max(1, min(SHAPE_COUNT, MAX_SHAPES)))

    def update():
        renderer.update()

    app.run()
