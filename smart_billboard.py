import pygame
import zmq
import os
import glob
import sys

# --- CONFIGURATION ---
ASSET_FOLDER = "assets"
TRANSITION_SPEED = 2.0  # Seconds to fade
ZMQ_PORT = "5555"

# --- PYGAME SETUP ---
pygame.init()
info = pygame.display.Info()
WIDTH, HEIGHT = info.current_w, info.current_h

# Set fullscreen
screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.FULLSCREEN)
pygame.mouse.set_visible(False)
clock = pygame.time.Clock()

# --- NETWORK SETUP (SUBSCRIBER) ---
context = zmq.Context()
socket = context.socket(zmq.SUB)
socket.connect(f"tcp://localhost:{ZMQ_PORT}")
socket.setsockopt_string(zmq.SUBSCRIBE, "")  # Subscribe to all messages

print(f"Billboard Face listening on port {ZMQ_PORT}...")

# --- ASSET LOADER ---
# Loads all images into RAM for smooth performance
assets = {}
print("Loading Assets...")

# 1. Load Idle Screen
idle_path = os.path.join(ASSET_FOLDER, "IDLE.png")
if os.path.exists(idle_path):
    img = pygame.image.load(idle_path).convert()
    assets["IDLE"] = pygame.transform.scale(img, (WIDTH, HEIGHT))
else:
    print("WARNING: IDLE.png not found! Creating black surface.")
    s = pygame.Surface((WIDTH, HEIGHT))
    s.fill((0, 0, 0))
    assets["IDLE"] = s

# 2. Load Store Images
for img_path in glob.glob(os.path.join(ASSET_FOLDER, "*.*")):
    filename = os.path.basename(img_path)
    name, ext = os.path.splitext(filename)
    if name == "IDLE": continue
    
    # Store names might come as "ZARA_Formal", we map "ZARA" to this image
    # or expects exact matches. We load whatever is there.
    try:
        img = pygame.image.load(img_path).convert()
        assets[name] = pygame.transform.scale(img, (WIDTH, HEIGHT))
        print(f"  Loaded: {name}")
    except:
        pass

# --- STATE VARIABLES ---
current_brand = "IDLE"
target_brand = "IDLE"
alpha = 255  # 0 to 255 (255 = fully current, 0 = fully target during transition? No, logic below)

# We actually blend two surfaces:
# Surface A (Old) -> Surface B (New)
# Logic: Always draw Surface B, then draw Surface A on top with varying alpha.
# When transition starts: Surface A is the old image, Surface B is new. 
# We fade Surface A from 255 (Opaque) down to 0 (Transparent).

display_surface_old = assets["IDLE"]
display_surface_new = assets["IDLE"]
transition_progress = 1.0 # 0.0 (Start) to 1.0 (Finished)

running = True
while running:
    dt = clock.tick(60) / 1000.0  # Delta time in seconds

    # 1. Check for Quit
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False

    # 2. Check Network for New Command (Non-blocking)
    try:
        message = socket.recv_json(flags=zmq.NOBLOCK)
        new_command = message.get("brand", "IDLE")
        
        # Strip sub-styles (e.g., "ZARA_Formal" -> "ZARA")
        # Assuming your assets are named "ZARA.jpg"
        clean_brand = new_command.split('_')[0] 
        
        # Safety fallback
        if clean_brand not in assets:
            print(f"Warning: No asset for {clean_brand}, defaulting to IDLE")
            clean_brand = "IDLE"

        if clean_brand != target_brand:
            print(f"Switching: {target_brand} -> {clean_brand}")
            
            # Start Transition
            # The "New" becomes the "Old" visually before we switch, 
            # effectively snapshotting the current screen.
            # But simpler logic:
            # Old surface gets assigned what was currently visible
            # New surface gets assigned the new asset
            
            if transition_progress < 1.0:
                # If we interrupt a fade, we snap the current blend to 'Old' 
                # (Complex to do perfectly, simple approach: just snap to New)
                pass

            display_surface_old = display_surface_new # The one we were looking at
            display_surface_new = assets[clean_brand] # The one coming in
            target_brand = clean_brand
            transition_progress = 0.0 # Reset fade
            
    except zmq.Again:
        pass # No message received

    # 3. Handle Fading
    if transition_progress < 1.0:
        transition_progress += dt / TRANSITION_SPEED
        if transition_progress > 1.0: transition_progress = 1.0

    # 4. Render
    # Draw the NEW image first (Bottom layer)
    screen.blit(display_surface_new, (0, 0))
    
    # Draw the OLD image on top, with fading alpha
    if transition_progress < 1.0:
        current_alpha = int(255 * (1.0 - transition_progress))
        display_surface_old.set_alpha(current_alpha)
        screen.blit(display_surface_old, (0, 0))
    
    pygame.display.flip()

pygame.quit()