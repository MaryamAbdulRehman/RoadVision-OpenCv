
# Import math to calculate distances between centroids.
import math


class CentroidTracker:

    # Initialize the tracker.
    def __init__(self, max_distance=50, max_disappeared=5):

        # Assign a unique ID to each new object.
        self.next_object_id = 1

        # Store registered objects and their centroids.
        self.objects = {}

        # Track how many frames an object has disappeared.
        self.disappeared = {}

        # Maximum distance allowed to match an existing object.
        self.max_distance = max_distance

        # Maximum frames an object can disappear before removal.
        self.max_disappeared = max_disappeared

    # Register a new object with a unique ID.
    def register(self, centroid):

        # Assign the next available object ID.
        object_id = self.next_object_id

        # Store the object's centroid.
        self.objects[object_id] = centroid

        # Initially, the object has not disappeared.
        self.disappeared[object_id] = 0

        # Prepare the ID for the next new object.
        self.next_object_id += 1

    # Remove an object that has disappeared for too long.
    def deregister(self, object_id):

        # Remove the object's centroid.
        del self.objects[object_id]

        # Remove its disappearance counter.
        del self.disappeared[object_id]

    # Match current detections with previously registered objects.
    def update(self, rectangles):

        # Calculate the centroid of every detected rectangle.
        input_centroids = []

        for (x, y, w, h) in rectangles:

            # Calculate the center X coordinate.
            center_x = int(x + w / 2)

            # Calculate the center Y coordinate.
            center_y = int(y + h / 2)

            # Store the centroid as an (x, y) pair.
            input_centroids.append((center_x, center_y))

        # If no objects are detected, update disappearance counters.
        if len(input_centroids) == 0:

            for object_id in list(self.disappeared.keys()):

                self.disappeared[object_id] += 1

                # Remove objects that disappeared for too many frames.
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            return self.objects

        # If this is the first detection, register all objects.
        if len(self.objects) == 0:

            for centroid in input_centroids:
                self.register(centroid)

            return self.objects

        # Get existing object IDs.
        object_ids = list(self.objects.keys())

        # Get their previously stored centroids.
        old_centroids = list(self.objects.values())

        # Store possible matches between old and new centroids.
        possible_matches = []

        # Compare every old centroid with every new centroid.
        for old_index, old_point in enumerate(old_centroids):

            for new_index, new_point in enumerate(input_centroids):

                # Calculate the Euclidean distance.
                distance = math.hypot(
                    old_point[0] - new_point[0],
                    old_point[1] - new_point[1]
                )

                # Save the distance and both indexes.
                possible_matches.append(
                    (distance, old_index, new_index)
                )

        # Try the closest matches first.
        possible_matches.sort()

        # Keep track of already matched objects and detections.
        used_old = set()
        used_new = set()

        # Match objects with their closest available detections.
        for distance, old_index, new_index in possible_matches:

            # Skip if either side has already been matched.
            if old_index in used_old or new_index in used_new:
                continue

            # Ignore matches that are too far away.
            if distance > self.max_distance:
                continue

            # Get the existing object's ID.
            object_id = object_ids[old_index]

            # Update its position.
            self.objects[object_id] = input_centroids[new_index]

            # Reset its disappearance counter.
            self.disappeared[object_id] = 0

            # Mark both as matched.
            used_old.add(old_index)
            used_new.add(new_index)

        # Handle existing objects that were not matched.
        for old_index, object_id in enumerate(object_ids):

            if old_index not in used_old:

                self.disappeared[object_id] += 1

                # Remove the object after too many missing frames.
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

        # Register detections that do not match existing objects.
        for new_index, centroid in enumerate(input_centroids):

            if new_index not in used_new:
                self.register(centroid)

        # Return all currently registered objects.
        return self.objects


# Run a small demonstration when this file is executed directly.
if __name__ == "__main__":

    # Create our tracker.
    tracker = CentroidTracker(max_distance=50)

    # Simulate detections in three video frames.
    frame_1 = [(100, 100, 40, 40), (300, 100, 40, 40)]
    frame_2 = [(105, 105, 40, 40), (305, 105, 40, 40)]
    frame_3 = [(110, 110, 40, 40), (310, 110, 40, 40)]

    # Process each simulated frame.
    for frame_number, detections in enumerate(
        [frame_1, frame_2, frame_3], start=1
    ):

        # Update object positions and IDs.
        tracked_objects = tracker.update(detections)

        # Display the current tracking results.
        print(f"\nFrame {frame_number}:")

        for object_id, centroid in tracked_objects.items():
            print(f"Object ID: {object_id}, Centroid: {centroid}")
