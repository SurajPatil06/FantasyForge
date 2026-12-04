extends CharacterBody3D

# Player nodes
@onready var neck: Node3D = $neck
@onready var head: Node3D = $neck/head
@onready var eyes: Node3D = $neck/head/eyes

@onready var standing_collision_shape: CollisionShape3D = $standing_collision_shape
@onready var crouching_collision_shape: CollisionShape3D = $crouching_collision_shape
@onready var camera_3d: Camera3D = $neck/head/eyes/Camera3D
@onready var animation_player: AnimationPlayer = $neck/head/eyes/AnimationPlayer

@onready var crouch_checker_ray: RayCast3D = $crouch_checker_ray
@onready var right_wallrun_ray: RayCast3D = $right_wallrun_ray
@onready var left_wallrun_ray: RayCast3D = $left_wallrun_ray
@onready var katana_animation: AnimationPlayer = $neck/head/katna/katana_animation

@onready var hit_box: Area3D = $"hit box"

# Speed vars
var current_speed = 5.0

const walking_speed = 5.0
const sprinting_speed = 8.0
const crouching_speed = 3.0

# States
var walking = false
var sprinting = false
var crouching = false
var sliding = false
var freelooking = false
var wallrunning = false

# Slide vars
var slide_timer = 0.0
var slide_timer_max = 1.0
var slide_vector = Vector2.ZERO
var slide_speed = 10.0

# Head bobbing vars
const head_bobbing_sprinting_speed = 22.0
const head_bobbing_walking_speed = 14.0
const head_bobbing_crouching_speed = 10.0

const head_bobbing_sprinting_intensity = 0.2
const head_bobbing_walking_intensity = 0.1
const head_bobbing_crouching_intensity = 0.05

var head_bobbing_current_intensity = 0.0
var head_bobbing_vector = Vector2.ZERO
var head_bobbing_index = 0.0

# Movement vars 
var crouching_depth = -0.5

const jump_velocity = 4.5

var lerp_speed = 10.0
var air_lerp_speed = 3.0

var fov_lerp = 5.0

var free_look_tilt_amount = 8.0

var last_velocity = Vector3.ZERO

# Creatures currently overlapping the sword
var current_targets: Array[Node3D] = []

# Input vars

var direction = Vector3.ZERO
const mouse_sens = 0.2

func _ready() -> void:
	Input.set_mouse_mode(Input.MOUSE_MODE_CAPTURED)
	hit_box.area_entered.connect(_on_hit_box_area_entered)
	hit_box.area_exited.connect(_on_hit_box_area_exited)
	
func _input(event: InputEvent) -> void:
	
	# Mouse looking logic
	if event is InputEventMouseMotion:
		if freelooking:
			neck.rotate_y(deg_to_rad(-event.relative.x * mouse_sens))
			neck.rotation.y = clamp(neck.rotation.y, deg_to_rad(-120), deg_to_rad(120))
		else:
			rotate_y(deg_to_rad(-event.relative.x * mouse_sens))
		head.rotate_x(deg_to_rad(-event.relative.y * mouse_sens))
		head.rotation.x = clamp(head.rotation.x ,deg_to_rad(-89), deg_to_rad(89))

func _physics_process(delta: float) -> void:
	
	# Getting movement input
	var input_dir := Input.get_vector("left", "right", "up", "down")
	
	# Exit game
	if Input.is_action_just_pressed('esc'):
		get_tree().quit()
	
	#attact triger
	if Input.is_action_just_pressed("attack"):
		katana_animation.play("attack_1")
		attack_target()
		
	# Handeling movement states
	
	# Slide begin logic
	if Input.is_action_just_pressed("slide") && input_dir != Vector2.ZERO && !sliding && !crouch_checker_ray.is_colliding():
		sliding = true
		freelooking = true
		slide_timer = slide_timer_max
		slide_vector = input_dir
	
	# Crouching
	if Input.is_action_pressed("crouch") || sliding:
		current_speed = lerp(current_speed, crouching_speed, delta * lerp_speed)
		head.position.y = lerp(head.position.y, crouching_depth, delta * lerp_speed)
		
		standing_collision_shape.disabled = true
		crouching_collision_shape.disabled = false
		
		walking = false
		sprinting = false
		crouching = true

	# Standing
	elif !crouch_checker_ray.is_colliding():
		standing_collision_shape.disabled = false
		crouching_collision_shape.disabled = true
		
		head.position.y = lerp(head.position.y, 0.0, delta * lerp_speed)
		
		# Sprinting
		if Input.is_action_pressed("sprint"):
			current_speed = lerp(current_speed, sprinting_speed, delta * lerp_speed)
			camera_3d.fov = lerp(camera_3d.fov, 100.0, delta*fov_lerp)
			
			walking = false
			sprinting = true
			crouching = false
		# Walking
		else:
			current_speed = lerp(current_speed, walking_speed, delta * lerp_speed)
			camera_3d.fov = lerp(camera_3d.fov, 75.0, delta*fov_lerp)
			
			walking = true
			sprinting = false
			crouching = false
			sliding = false
			
	# Handle Freelooking
	if Input.is_action_pressed("freelook") || sliding:
		freelooking = true
		
		if sliding:
			eyes.rotation.z = lerp(eyes.rotation.z, -deg_to_rad(7.0) , lerp_speed * delta)
		else:
			eyes.rotation.z = lerp(eyes.rotation.z, -deg_to_rad(neck.rotation.y * free_look_tilt_amount) , lerp_speed * delta)
	else:
		freelooking = false
		neck.rotation.y = lerp(neck.rotation.y, 0.0 , lerp_speed * delta)
		eyes.rotation.z = lerp(eyes.rotation.z , 0.0, delta * lerp_speed)
	
	# Handle sliding 
	if sliding:
		slide_timer -= delta
		if slide_timer <= 0:
			sliding = false
			freelooking = false
	
	# Handel bobbing
	if sprinting:
		head_bobbing_current_intensity = head_bobbing_sprinting_intensity
		head_bobbing_index += head_bobbing_sprinting_speed * delta
	elif walking:
		head_bobbing_current_intensity = head_bobbing_walking_intensity
		head_bobbing_index += head_bobbing_walking_speed * delta
	elif crouching:
		head_bobbing_current_intensity = head_bobbing_crouching_intensity
		head_bobbing_index += head_bobbing_crouching_speed * delta
		
	if is_on_floor() && !sliding && input_dir != Vector2.ZERO:
		head_bobbing_vector.y  = sin(head_bobbing_index)
		head_bobbing_vector.x  = sin(head_bobbing_index/2) + 0.5
		
		eyes.position.y = lerp(eyes.position.y, head_bobbing_vector.y * (head_bobbing_current_intensity/2.0), lerp_speed * delta)
		eyes.position.x = lerp(eyes.position.x, head_bobbing_vector.x * head_bobbing_current_intensity, lerp_speed * delta)
	else:
		eyes.position.y = lerp(eyes.position.y, 0.0, lerp_speed * delta)
		eyes.position.x = lerp(eyes.position.x, 0.0, lerp_speed * delta)
		
	# Add the gravity.
	if not is_on_floor():
		velocity += get_gravity() * delta
		sliding = false
		
	# Handle jump.
	if Input.is_action_just_pressed("jump") and is_on_floor():
		velocity.y = jump_velocity 
		sliding = false
		animation_player.play("jump")
		
	# Handle landing
	if is_on_floor():
		if last_velocity.y < 0.0:
			animation_player.play("landing")

	# Get the input direction and handle the movement/deceleration.
	# As good practice, you should replace UI actions with custom gameplay actions.
	if is_on_floor():
		direction = lerp(direction, (transform.basis * Vector3(input_dir.x, 0, input_dir.y)).normalized(), delta * lerp_speed)
	else:
		if input_dir != Vector2.ZERO:
			direction = lerp(direction, (transform.basis * Vector3(input_dir.x, 0, input_dir.y)).normalized(), delta * air_lerp_speed)
	
	if sliding:
		direction = (transform.basis * Vector3(slide_vector.x, 0, slide_vector.y)).normalized()
		current_speed = (slide_timer + 0.1) * slide_speed

	if direction:
		velocity.x = direction.x * current_speed
		velocity.z = direction.z * current_speed
		
	else:
		velocity.x = move_toward(velocity.x, 0, current_speed)
		velocity.z = move_toward(velocity.z, 0, current_speed)

	last_velocity = velocity
	
	move_and_slide()

func attack_target() -> void:
	
	if current_targets.is_empty():
		print("No creature in sword range!")
		return

	var closest_creature: Node3D = null
	var closest_distance = INF
	
	for creature in current_targets:
	
		if not is_instance_valid(creature):
			continue
		
		var distance = global_position.distance_to(creature.global_position)
			
		if distance < closest_distance:
			closest_distance = distance
			closest_creature = creature
			
	if closest_creature != null:
		closest_creature.take_damage(20)
	

func _on_hit_box_area_entered(area: Area3D) -> void:
	var creature = area.get_parent()
	
	if creature == null:
		return
		
	if not creature.has_method("take_damage"):
		return
		
	if not current_targets.has(creature):
		current_targets.append(creature)
		
	print("Target detected: ", creature.name)
	
func _on_hit_box_area_exited(area: Area3D) -> void:
	var creature = area.get_parent()
	
	if creature != null:
		current_targets.erase(creature)
	print("Target left: ", creature.name)
