shader_type canvas_item;

// Godot 4.5.2 requirement
uniform sampler2D SCREEN_TEXTURE : hint_screen_texture, filter_linear_mipmap;

uniform float thickness = 0.05;
uniform vec4 outline_color : source_color = vec4(0.0, 0.0, 0.0, 1.0);

void fragment() {
    vec2 pix = SCREEN_PIXEL_SIZE;
    vec3 c = texture(SCREEN_TEXTURE, SCREEN_UV).rgb;

    float diff = 0.0;
    diff += distance(c, texture(SCREEN_TEXTURE, SCREEN_UV + vec2(thickness * pix.x, 0.0)).rgb);
    diff += distance(c, texture(SCREEN_TEXTURE, SCREEN_UV - vec2(thickness * pix.x, 0.0)).rgb);
    diff += distance(c, texture(SCREEN_TEXTURE, SCREEN_UV + vec2(0.0, thickness * pix.y)).rgb);
    diff += distance(c, texture(SCREEN_TEXTURE, SCREEN_UV - vec2(0.0, thickness * pix.y)).rgb);

    if (diff > 0.1) {
        COLOR = outline_color;
    } else {
        COLOR = vec4(c, 1.0);
    }
}
