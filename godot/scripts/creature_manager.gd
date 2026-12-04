
extends Node3D

const CREATURE_SCENE = preload("res://scenes/creature.tscn")
const API_URL = "http://127.0.0.1:8000"

@onready var http_request: HTTPRequest = $HTTPRequest

var spawn_positions = [
	Vector3(-4, 5, 5),
	Vector3(0, 5, 5),
	Vector3(4, 5, 5),
	Vector3(-4, 5, -5),
	Vector3(0, 5, -5),
	Vector3(4, 5, -5)
]

var spawned_creatures: Array[Node3D] = []

var is_generating := false
var downloading_mesh := false


func _ready() -> void:

	if http_request == null:
		push_error("HTTPRequest node not found!")
		return

	http_request.request_completed.connect(_on_request_completed)

	randomize()

	print("FantasyForge Godot integration ready!")
	print("Press R to generate a creature.")


# ==========================================
# INPUT
# ==========================================

func _process(_delta: float) -> void:

	if Input.is_action_just_pressed("reload"):
		request_generation()


# ==========================================
# REQUEST PYTHON GENERATION
# ==========================================

func request_generation() -> void:

	if is_generating:
		print("Generation already in progress!")
		return

	print("Sending generation request to FantasyForge AI...")

	is_generating = true
	downloading_mesh = false

	var headers = [
        "Content-Type: application/json"
	]

	var data = {
		"creature_index": randi_range(0, 361),
		"noise_strength": 0.3
	}

	var error = http_request.request(
		API_URL + "/generate",
		headers,
		HTTPClient.METHOD_POST,
		JSON.stringify(data)
	)

	if error != OK:
		is_generating = false
		push_error("Could not connect to Python server: " + str(error))


# ==========================================
# HANDLE PYTHON RESPONSE
# ==========================================

func _on_request_completed(
	result: int,
	response_code: int,
	_headers: PackedStringArray,
	body: PackedByteArray
) -> void:

	if result != HTTPRequest.RESULT_SUCCESS:
		is_generating = false
		push_error("HTTP request failed: " + str(result))
		return

	if response_code != 200:
		is_generating = false
		downloading_mesh = false
		push_error("HTTP status: " + str(response_code))
		print(body.get_string_from_utf8())
		return

	# --------------------------------------
	# GENERATION RESPONSE
	# --------------------------------------

	if not downloading_mesh:

		var response = JSON.parse_string(
			body.get_string_from_utf8()
		)

		if typeof(response) != TYPE_DICTIONARY:
			is_generating = false
			push_error("Invalid Python response!")
			return

		if not response.get("success", false):
			is_generating = false
			push_error("Creature generation failed!")
			return

		var creature_data = response.get("creature", {})
		var creature_id = str(creature_data.get("id", ""))

		if creature_id.is_empty():
			is_generating = false
			push_error("Missing creature ID!")
			return

		print("Creature generated: ", creature_id)
		print("Downloading OBJ mesh...")

		downloading_mesh = true

		var error = http_request.request(
			API_URL + "/generated/" + creature_id + ".obj"
		)

		if error != OK:
			is_generating = false
			downloading_mesh = false
			push_error("Could not download generated OBJ!")

		return

	# --------------------------------------
	# OBJ DOWNLOAD RESPONSE
	# --------------------------------------

	var obj_text = body.get_string_from_utf8()

	var mesh = parse_obj(obj_text)

	if mesh == null:
		is_generating = false
		downloading_mesh = false
		push_error("Could not parse generated OBJ!")
		return

	spawn_creature(mesh)

	is_generating = false
	downloading_mesh = false

	print("FantasyForge creature spawned successfully!")


# ==========================================
# PARSE OBJ INTO GODOT ARRAYMESH
# ==========================================

func parse_obj(obj_text: String) -> ArrayMesh:

	var vertices: Array[Vector3] = []
	var triangles: Array[int] = []

	for line in obj_text.split("\n"):

		var parts = line.strip_edges().split(" ", false)

		if parts.is_empty():
			continue

		# Vertex
		if parts[0] == "v" and parts.size() >= 4:

			vertices.append(
				Vector3(
					float(parts[1]),
					float(parts[2]),
					float(parts[3])
				)
			)

		# Face
		elif parts[0] == "f" and parts.size() >= 4:

			var face_indices: Array[int] = []

			for i in range(1, parts.size()):

				var index_parts = parts[i].split("/")
				var vertex_index = int(index_parts[0])

				# Support positive and negative OBJ indices
				if vertex_index > 0:
					vertex_index -= 1
				else:
					vertex_index = vertices.size() + vertex_index

				if vertex_index < 0 or vertex_index >= vertices.size():
					push_error("Invalid OBJ vertex index!")
					return null

				face_indices.append(vertex_index)

			# Triangulate polygon faces
			for i in range(1, face_indices.size() - 1):

				# Reverse winding to correct outward-facing normals
				triangles.append(face_indices[0])
				triangles.append(face_indices[i + 1])
				triangles.append(face_indices[i])

	if vertices.is_empty() or triangles.is_empty():
		return null

	# Build ArrayMesh
	var surface_tool = SurfaceTool.new()

	surface_tool.begin(Mesh.PRIMITIVE_TRIANGLES)

	for index in triangles:
		surface_tool.add_vertex(vertices[index])

	surface_tool.generate_normals()

	return surface_tool.commit()


# ==========================================
# SPAWN CREATURE
# ==========================================

func spawn_creature(mesh: ArrayMesh) -> void:

	# Keep a maximum of six creatures
	if spawned_creatures.size() >= spawn_positions.size():

		var oldest = spawned_creatures.pop_front()

		if is_instance_valid(oldest):
			oldest.queue_free()

	var spawn_index = spawned_creatures.size()

	var creature = CREATURE_SCENE.instantiate()

	creature.name = "FantasyForge_Creature_" + str(Time.get_ticks_msec())

	add_child(creature)

	creature.global_position = spawn_positions[spawn_index]

	spawned_creatures.append(creature)

	# Assign generated mesh
	var mesh_instance = creature.get_node_or_null("MeshInstance3D")

	if mesh_instance == null:
		push_error("MeshInstance3D not found in creature.tscn!")
		creature.queue_free()
		spawned_creatures.erase(creature)
		return

	mesh_instance.mesh = mesh

	# Material and face culling
	var material = StandardMaterial3D.new()

	material.cull_mode = BaseMaterial3D.CULL_BACK
	material.shading_mode = BaseMaterial3D.SHADING_MODE_PER_PIXEL

	mesh_instance.material_override = material

	# Generate collision
	var collision = creature.get_node_or_null(
        "HitArea/CollisionShape3D"
	)

	if collision != null:
		collision.shape = mesh.create_convex_shape()

	print("Spawned creature at: ", creature.global_position)
