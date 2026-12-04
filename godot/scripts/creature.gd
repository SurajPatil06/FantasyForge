
extends Node3D

@export var max_health: int = 100

var current_health: int

@onready var hit_area = get_node_or_null("HitArea")
@onready var mesh_instance = get_node_or_null("MeshInstance3D")


# Random hovering movement
@export var wander_radius: float = 2.5
@export var wander_speed: float = 1.2
@export var float_height: float = 0.25
@export var float_speed: float = 1.5

var home_position: Vector3
var target_position: Vector3

var float_time: float = 0.0
var movement_initialized: bool = false

var rng = RandomNumberGenerator.new()


func _ready() -> void:

	if hit_area == null:
		push_error("HitArea node not found in " + name)
		return

	current_health = max_health

	hit_area.collision_layer = 1 << 3
	hit_area.monitorable = true


func _process(delta: float) -> void:

	if not movement_initialized:
		home_position = global_position
		target_position = home_position

		rng.randomize()
		choose_new_target()

		movement_initialized = true

	float_time += delta

	# Move towards random target
	var current_position = global_position
	var movement_direction = target_position - current_position
	movement_direction.y = 0

	if movement_direction.length() > 0.15:

		var movement = movement_direction.normalized() * wander_speed * delta

		global_position.x += movement.x
		global_position.z += movement.z

	else:
		choose_new_target()

	# Floating animation
	global_position.y = home_position.y + sin(float_time * float_speed) * float_height


func choose_new_target() -> void:

	var angle = rng.randf_range(0.0, TAU)
	var distance = sqrt(rng.randf()) * wander_radius

	var offset = Vector3(
		cos(angle) * distance,
		0,
		sin(angle) * distance
	)

	target_position = home_position + offset


func take_damage(amount: int) -> void:

	current_health = max(current_health - amount, 0)

	print(name, " HP: ", current_health)

	if current_health <= 0:
		queue_free()
