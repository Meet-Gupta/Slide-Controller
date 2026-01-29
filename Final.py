import cv2
import os
import math
import numpy as np
from cvzone.HandTrackingModule import HandDetector
from PIL import ImageFont, ImageDraw, Image

os.environ["QT_QPA_PLATFORM"] = "xcb"

# ===== CONFIGURATION =====
screen_width, screen_height = 1600, 900
cam_width, cam_height = 400, 300
bar_height = 200
slide_1x_width, slide_1x_height = 1280, 720
slide_margin_x, slide_margin_y = 60, 40
cam_input_width, cam_input_height = 640, 480
slide_panel_width = screen_width - cam_width
slide_panel_height = screen_height

# ===== COLORS =====
bg_color = (55, 55, 55)
bar_color = (40, 40, 40)
text_color = (255, 255, 255)
accent_color = (200, 200, 200)
cursor_color = (0, 0, 255)  # Red

font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# ===== CAMERA =====
cam = cv2.VideoCapture(0)
cam.set(3, cam_input_width)
cam.set(4, cam_input_height)

# ===== SLIDES =====
folder = "ppt"
slides = sorted(os.listdir(folder), key=len)
slide_idx = 0
zoom_factor = 1.0

# ===== HAND DETECTOR =====
detector = HandDetector(detectionCon=0.7, maxHands=1)

# ===== CONTROL =====
button_pressed = False
button_delay = 20
button_counter = 0
last_command = "None"

# Variables to store zoom state
persistent_cursor_x = slide_panel_width // 2
persistent_cursor_y = slide_panel_height // 2
is_zooming = False

commands_list = [
    "Thumb  >  Previous Slide",
    "Thumb + Pinky  >  Next Slide",
    "Thumb + Index  >  Zoom In / Out"
]

font = cv2.FONT_HERSHEY_SIMPLEX
prev_distance = None

# ===== MAIN LOOP =====
while True:
    success, frame = cam.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    hands, img = detector.findHands(frame, flipType=True)
    img_small = cv2.resize(img, (cam_width, cam_height))

    # Reset zooming flag each frame
    is_zooming = False
    
    detected_command = None
    if hands and not button_pressed:
        hand = hands[0]
        fingers = detector.fingersUp(hand)
        thumb, index, middle, ring, pinky = fingers

        # Previous Slide → Thumb only
        if fingers == [1, 0, 0, 0, 0]:
            if slide_idx > 0:
                slide_idx -= 1
                button_pressed = True
                detected_command = "Previous Slide"

        # Next Slide → Thumb + Pinky
        elif fingers == [1, 0, 0, 0, 1]:
            if slide_idx < len(slides) - 1:
                slide_idx += 1
                button_pressed = True
                detected_command = "Next Slide"

        # Zoom → Thumb + Index
        elif thumb == 1 and index == 1 and middle == 0 and ring == 0 and pinky == 0:
            # >>> MOD: Set zooming flag
            is_zooming = True
            
            x1, y1 = hand['lmList'][4][0], hand['lmList'][4][1]
            x2, y2 = hand['lmList'][8][0], hand['lmList'][8][1] # Index tip (our cursor)
            
            # >>> MOD: Map cursor from camera (0-640, 0-480) to slide panel (0-1200, 0-900)
            persistent_cursor_x = int(np.interp(x2, [0, cam_input_width], [0, slide_panel_width]))
            persistent_cursor_y = int(np.interp(y2, [0, cam_input_height], [0, slide_panel_height]))

            distance = math.hypot(x2 - x1, y2 - y1)
            zoom_factor = np.interp(distance, [40, 200], [0.5, 2.0])
            detected_command = f"Zoom {zoom_factor:.2f}x"

    if detected_command:
        last_command = detected_command

    if button_pressed:
        button_counter += 1
        if button_counter > button_delay:
            button_counter = 0
            button_pressed = False

    # ===== SLIDE PROCESSING =====
    slide_path = os.path.join(folder, slides[slide_idx])
    slide = cv2.imread(slide_path)
    if slide is None:
        slide = np.zeros((slide_1x_height, slide_1x_width, 3), np.uint8)
    else:
        new_w = int((slide_1x_width - 2 * slide_margin_x) * zoom_factor)
        new_h = int((slide_1x_height - 2 * slide_margin_y) * zoom_factor)
        slide_zoom = cv2.resize(slide, (new_w, new_h))

        slide_final = np.zeros((slide_panel_height, slide_panel_width, 3), np.uint8)

        for y in range(slide_final.shape[0]):
            shade = int(bg_color[0] + y * 0.04)
            slide_final[y, :] = (shade, shade, shade)

        # Calculate proportional position of the cursor
        prop_x = persistent_cursor_x / slide_panel_width
        prop_y = persistent_cursor_y / slide_panel_height

        # Find the corresponding point on the *zoomed* image
        focal_point_on_image_x = prop_x * new_w
        focal_point_on_image_y = prop_y * new_h

        # Calculate the top-left corner (start_x, start_y) to center the focal point
        start_x = int(persistent_cursor_x - focal_point_on_image_x)
        start_y = int(persistent_cursor_y - focal_point_on_image_y)

        src_x1 = max(0, -start_x)
        src_y1 = max(0, -start_y)
        dst_x1 = max(0, start_x)
        dst_y1 = max(0, start_y)
        dst_x2 = min(slide_final.shape[1], start_x + new_w)
        dst_y2 = min(slide_final.shape[0], start_y + new_h)
        src_x2 = src_x1 + (dst_x2 - dst_x1)
        src_y2 = src_y1 + (dst_y2 - dst_y1)

        slide_final[dst_y1:dst_y2, dst_x1:dst_x2] = slide_zoom[src_y1:src_y2, src_x1:src_x2]

        #Draw the cursor if currently zooming
        if is_zooming:
            # Clamp coordinates to ensure they are drawable
            cursor_draw_x = max(0, min(persistent_cursor_x, slide_panel_width - 1))
            cursor_draw_y = max(0, min(persistent_cursor_y, slide_panel_height - 1))
            cv2.circle(slide_final, (cursor_draw_x, cursor_draw_y), 10, cursor_color, 2)
            cv2.circle(slide_final, (cursor_draw_x, cursor_draw_y), 1, cursor_color, -1) # center dot
        
        slide = slide_final

    # ===== COMBINE VIEW =====
    combined = np.zeros((screen_height, screen_width, 3), np.uint8)
    combined[:] = bg_color
    combined[0:cam_height, 0:cam_width] = img_small
    combined[screen_height - bar_height:screen_height, 0:cam_width] = bar_color

    bar_y = screen_height - bar_height
    cv2.putText(combined, f"{last_command}", (20, bar_y + 45),
                font, 0.9, accent_color, 2)
    for i, cmd in enumerate(commands_list):
        cv2.putText(combined, cmd, (20, bar_y + 85 + i * 35),
                    font, 0.6, text_color, 1)

    combined[0:screen_height, cam_width:screen_width] = slide

# ===== SLIDE NUMBER SMALL WITH TRANSPARENT BACKGROUND =====
    pil_img = Image.fromarray(combined).convert("RGBA")
    draw = ImageDraw.Draw(pil_img)
    font_pil = ImageFont.truetype(font_path, 28)

    slide_text = f"{slide_idx + 1}/{len(slides)}"
    text_bbox = draw.textbbox((0, 0), slide_text, font=font_pil)
    text_w, text_h = text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]
    pad = 10

    rect_w, rect_h = text_w + pad * 2, text_h + pad * 2
    x = screen_width - rect_w - 50
    y = screen_height - rect_h - 45

    # Softer light-grey semi-transparent background
    rect = Image.new("RGBA", (rect_w, rect_h), (180, 180, 180, 150))
    mask = Image.new("L", rect.size, 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rounded_rectangle([0, 0, rect_w, rect_h], radius=15, fill=255)
    pil_img.paste(rect, (x, y), mask)

    # Center text inside the rectangle
    text_x = x + (rect_w - text_w) // 2
    text_y = y + (rect_h - text_h) // 2 - 2
    draw.text((text_x, text_y), slide_text, font=font_pil, fill=(255, 255, 255, 255))

    combined = np.array(pil_img.convert("RGB"))


    cv2.imshow("Gesture Presentation", combined)
    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()