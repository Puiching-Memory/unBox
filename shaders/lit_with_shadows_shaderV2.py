from ursina import color
from ursina.shader import Shader
from ursina.vec2 import Vec2
from ursina.vec3 import Vec3

# OpenGL 4.6 (GLSL 460 core) shader
lit_with_shadows_shader = Shader(
    language=Shader.GLSL,
    name='lit_with_shadows_shader',
    vertex='''#version 460 core

uniform struct LightSource {
    vec4 position;
    vec3 color;
    vec3 attenuation;
    vec3 spotDirection;
    float spotCosCutoff;
    float spotExponent;
    sampler2DShadow shadowMap;
    mat4 shadowViewMatrix;
} p3d_LightSource[1];

uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelViewMatrix;
uniform mat3 p3d_NormalMatrix;

layout(location=0) in vec4 vertex;
layout(location=2) in vec3 normal;
layout(location=4) in vec4 p3d_Color;
layout(location=8) in vec2 p3d_MultiTexCoord0;

uniform vec2 texture_scale;
uniform vec2 texture_offset;

out vec2 texcoords;
out vec4 vertex_color;
out vec3 vertex_position;
out vec3 normal_vector;
out vec4 shadow_coord0;

void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * vertex;
    vertex_position = vec3(p3d_ModelViewMatrix * vertex);
    normal_vector = normalize(p3d_NormalMatrix * normal);
    shadow_coord0 = p3d_LightSource[0].shadowViewMatrix * vec4(vertex_position, 1.0);
    texcoords = (p3d_MultiTexCoord0 * texture_scale) + texture_offset;
    vertex_color = p3d_Color;
}
''',
    fragment='''#version 460 core

uniform struct LightSource {
    vec4 position;
    vec3 color;
    vec3 attenuation;
    vec3 spotDirection;
    float spotCosCutoff;
    float spotExponent;
    sampler2DShadow shadowMap;
    mat4 shadowViewMatrix;
} p3d_LightSource[1];

uniform sampler2D p3d_Texture0;
uniform vec4 p3d_ColorScale;
in vec2 texcoords;

in vec4 vertex_color;
out vec4 fragment_color;

in vec3 vertex_position;
in vec3 normal_vector;
in vec4 shadow_coord0;

uniform float shadow_bias;
uniform float shadow_blur;   // 采样半径（投影空间像素）
uniform int shadow_samples;  // 1, 4, 8 支持快速路径

uniform float shadow_strength;

// Lighting model controls (IQ-inspired)
uniform vec3 ambient_top_color;     // 上半球（天空）环境色
uniform vec3 ambient_bottom_color;  // 下半球（地面）环境色
uniform vec3 backlight_color;       // 反向背光颜色
uniform float backlight_strength;   // 反向背光强度
uniform vec3 specular_color;        // 高光颜色
uniform float shininess;            // 高光粗糙度（指数）

float compute_shadow_factor() {
    vec4 sc = shadow_coord0;
    sc.z += shadow_bias;

    // 1-tap
    if (shadow_samples <= 1) {
        return textureProj(p3d_LightSource[0].shadowMap, sc);
    }

    // 4-tap Poisson
    if (shadow_samples <= 4) {
        const vec2 K[4] = vec2[4](
            vec2( 0.5,  0.0),
            vec2(-0.5,  0.0),
            vec2( 0.0,  0.5),
            vec2( 0.0, -0.5)
        );
        float w = shadow_blur;
        float s = 0.0;
        for (int j = 0; j < 4; ++j) {
            vec4 osc = sc; osc.xy += K[j] * w;
            s += textureProj(p3d_LightSource[0].shadowMap, osc);
        }
        return s * 0.25;
    }

    // 8-tap Poisson
    {
        const vec2 K[8] = vec2[8](
            vec2(-0.61, -0.11), vec2( 0.27, -0.63),
            vec2( 0.65,  0.24), vec2(-0.21,  0.67),
            vec2(-0.73,  0.58), vec2( 0.11,  0.91),
            vec2( 0.87, -0.48), vec2(-0.14, -0.95)
        );
        float w = shadow_blur;
        float s = 0.0;
        for (int j = 0; j < 8; ++j) {
            vec4 osc = sc; osc.xy += K[j] * w;
            s += textureProj(p3d_LightSource[0].shadowMap, osc);
        }
        return s * (1.0/8.0);
    }
}

void main() {
    vec4 base = texture(p3d_Texture0, texcoords) * p3d_ColorScale * vertex_color;
    vec3 albedo = base.rgb;
    float alpha = base.a;

    vec3 N = normalize(normal_vector);
    vec3 V = normalize(-vertex_position);

    // Hemisphere ambient: blend between bottom and top colors using normal.y
    float ny = clamp(0.5 + 0.5 * N.y, 0.0, 1.0);
    vec3 hemi_ambient = mix(ambient_bottom_color, ambient_top_color, ny);
    vec3 total_light = hemi_ambient;
    // Single-light fast path
    vec3 Ldir;
    float attenuation = 1.0;
    if (p3d_LightSource[0].position.w == 0.0) {
        // directional light
        Ldir = normalize(p3d_LightSource[0].position.xyz);
    } else {
        // point/spot light (no spot cutoff applied here)
        vec3 diff_vec = p3d_LightSource[0].position.xyz - vertex_position;
        float dist = max(length(diff_vec), 1e-4);
        Ldir = diff_vec / dist;
        vec3 att = p3d_LightSource[0].attenuation;
        attenuation = 1.0 / max(att.x + att.y * dist + att.z * dist * dist, 1e-4);
    }

    float NdotL = max(dot(N, Ldir), 0.0);
    vec3 diffuse = p3d_LightSource[0].color * NdotL;

    vec3 H = normalize(Ldir + V);
    float NdotH = max(dot(N, H), 0.0);
    float spec = (NdotL > 0.0) ? pow(NdotH, shininess) : 0.0;
    float fresnel = pow(clamp(1.0 + dot(N, V), 0.0, 1.0), 5.0);
    vec3 specular = specular_color * spec * (0.1 + 0.9 * fresnel);

    float s = compute_shadow_factor();
    s = mix(1.0, s, clamp(shadow_strength, 0.0, 1.0));

    // Back light from opposite horizontal direction (adds soft rim on shadowed side)
    vec3 ligbak = normalize(vec3(-Ldir.x, 0.0, -Ldir.z));
    float back = clamp(0.4 + 0.6 * dot(N, ligbak), 0.0, 1.0);
    vec3 back_term = backlight_color * back * backlight_strength;

    vec3 light_term = (diffuse + specular) * s + back_term;
    total_light += light_term * attenuation;

    vec3 lit_rgb = albedo * total_light;
    fragment_color = vec4(lit_rgb, alpha);
}
''',
    default_input={
        'texture_scale': Vec2(1, 1),
        'texture_offset': Vec2(0, 0),
        'shadow_bias': 0.001,
        'shadow_blur': .005,
        'shadow_samples': 4,
        'shadow_strength': 1.0,
        # Lighting defaults (IQ-inspired)
        'ambient_top_color': Vec3(0.15, 0.25, 0.35),
        'ambient_bottom_color': Vec3(0.10, 0.08, 0.06),
        'backlight_color': Vec3(0.10, 0.11, 0.12),
        'backlight_strength': 0.4,
        'specular_color': Vec3(1.0, 1.0, 1.0),
        'shininess': 32.0,
    }
)

if __name__ == '__main__':
    from ursina import *

    app = Ursina()
    shader = lit_with_shadows_shader

    a = Entity(model='cube', shader=shader, y=1, color=color.light_gray)
    Entity(model='sphere', texture='shore', y=2, x=1, shader=shader)

    Entity(model='plane', scale=16, texture='grass', shader=lit_with_shadows_shader)
    from ursina.lights import DirectionalLight
    sun = DirectionalLight(shadow_map_resolution=(2048,2048))
    sun.look_at(Vec3(-1,-1,-10))
    scene.fog_density = (1, 50)
    Sky(color=color.light_gray,)
    EditorCamera()

    def update():
        a.x += (held_keys['d'] - held_keys['a']) * time.dt * 5
        a.y += (held_keys['e'] - held_keys['q']) * time.dt * 5
        a.z += (held_keys['w'] - held_keys['s']) * time.dt * 5


    def input(key):
        if key == 'r':
            if sun.color == color.white:
                sun.color = color.red
            else:
                sun.color = color.white

    app.run()
