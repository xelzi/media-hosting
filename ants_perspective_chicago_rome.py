import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# =========================
# CONFIG (Chicago & Rome)
# =========================
# Chicago, USA
chi_lat_deg = 41.8781
chi_lon_deg = -87.6298
# Rome, Italy
rome_lat_deg = 41.9028
rome_lon_deg = 12.4964

duration_s      = 5.5
fps             = 30
save_mp4        = False
save_gif        = True
lock_camera_to_midpoint = True

R_earth_km = 6371.0  # Earth radius (km)

grid_color = (0.82, 0.82, 0.82)
friend1_color = "#1f77b4"
friend2_color = "#d62728"

# =========================
# GEOMETRY HELPERS
# =========================
deg = np.pi/180.0

def sph_to_cart(phi, lam):
    # Earth-scaled Cartesian (km)
    x = R_earth_km * np.cos(phi) * np.cos(lam)
    y = R_earth_km * np.cos(phi) * np.sin(lam)
    z = R_earth_km * np.sin(phi)
    return np.array([x, y, z])

def great_circle_meridian(lon_deg):
    phi = np.linspace(-90*deg, 90*deg, 361)
    lam = np.full_like(phi, lon_deg*deg)
    return sph_to_cart(phi, lam)

def wrap_dlon(dlam):
    # wrap to [-pi, pi]
    return (dlam + np.pi) % (2*np.pi) - np.pi

def enu_from_latlon(phi_ref, lam_ref, phi_pts, lam_pts, R=R_earth_km):
    """
    Local tangent-plane (east,north) in kilometers centered at (phi_ref, lam_ref).
    """
    dlam = wrap_dlon(lam_pts - lam_ref)
    east_km  = R * np.cos(phi_ref) * dlam
    north_km = R * (phi_pts - phi_ref)
    return east_km, north_km

def lon_midpoint(lam1, lam2):
    # robust “mid” longitude via vector average on unit circle
    return np.arctan2(np.sin(lam1)+np.sin(lam2), np.cos(lam1)+np.cos(lam2))

# Easing
def ease_in_out(t):
    return 0.5 - 0.5*np.cos(np.pi*t)

# =========================
# PARAMS (city starts)
# =========================
phi1_0 = chi_lat_deg * deg
lam1   = chi_lon_deg * deg
phi2_0 = rome_lat_deg * deg
lam2   = rome_lon_deg * deg

phi_end = 90.0 * deg  # North Pole

n_frames = int(duration_s * fps)

# =========================
# FIGURE
# =========================
plt.close("all")
fig = plt.figure(figsize=(11,5))

# Left: 3D globe (Earth scale, km)
ax_globe = fig.add_subplot(1,2,1, projection="3d")
ax_globe.set_title("Global view: Chicago & Rome meridians")
ax_globe.set_box_aspect([1,1,1])
ax_globe.view_init(elev=22, azim=35)
# ax_globe.set_xlabel("x (km)"); ax_globe.set_ylabel("y (km)"); ax_globe.set_zlabel("z (km)")
ax_globe.set_xlim(-R_earth_km, R_earth_km)
ax_globe.set_ylim(-R_earth_km, R_earth_km)
ax_globe.set_zlim(-R_earth_km, R_earth_km)

# Graticule (parallels)
lat_lines = np.linspace(-60, 60, 7)
lon_lines = np.linspace(-180, 180, 13)
for la in lat_lines:
    lam = np.linspace(-180*deg, 180*deg, 361)
    phi = np.full_like(lam, la*deg)
    X,Y,Z = sph_to_cart(phi, lam)
    ax_globe.plot(X, Y, Z, lw=0.5, color=grid_color)
# Graticule (meridians)
for lo in lon_lines:
    xyz = great_circle_meridian(lo)
    ax_globe.plot(xyz[0], xyz[1], xyz[2], lw=0.5, color=grid_color)

# Featured meridians
mer1 = great_circle_meridian(chi_lon_deg)
mer2 = great_circle_meridian(rome_lon_deg)
ax_globe.plot(mer1[0], mer1[1], mer1[2], lw=1.5, color=friend1_color, alpha=0.7, label="Chicago meridian")
ax_globe.plot(mer2[0], mer2[1], mer2[2], lw=1.5, color=friend2_color, alpha=0.7, label="Rome meridian")
ax_globe.set_xticks([])
ax_globe.set_yticks([])
ax_globe.set_zticks([])
ax_globe.set_xticklabels([])
ax_globe.set_yticklabels([])
ax_globe.set_zticklabels([])
# Friends (moving points) — use set_data_3d (older Matplotlib friendly)
friend1_pt, = ax_globe.plot([], [], [], 'o', ms=8, color=friend1_color)
friend2_pt, = ax_globe.plot([], [], [], 'o', ms=8, color=friend2_color)
# Optional: mark North Pole subtly
ax_globe.plot([0],[0],[R_earth_km], 'ko', ms=5)

# Right: Local tangent plane (midpoint between walkers), in km
ax_local = fig.add_subplot(1,2,2)
ax_local.set_xlabel("East (km, relative to midpoint)")
ax_local.set_ylabel("North (km, relative to midpoint)")
ax_local.set_title("Local tangent plane (friends' relative positions)")
ax_local.set_aspect("equal", adjustable="box")

local_lat_lines = []
local_lon_lines = []

ant_line1, = ax_local.plot([], [], lw=2, color=friend1_color)
ant_line2, = ax_local.plot([], [], lw=2, color=friend2_color)
ant_f1, = ax_local.plot([], [], 'o', ms=8, color=friend1_color)
ant_f2, = ax_local.plot([], [], 'o', ms=8, color=friend2_color)
ant_pole, = ax_local.plot([], [], '^', ms=6, color='k')

sep_text = ax_local.text(0.02, 0.98, "", transform=ax_local.transAxes, va="top", ha="left")

def draw_local_grid(phi_ref, lam_ref, phi1, phi2):
    # clear old grid
    for ln in local_lat_lines + local_lon_lines:
        ln.remove()
    local_lat_lines[:] = []
    local_lon_lines[:] = []

    # current east–west gap (km) at reference latitude
    dlam_pair = wrap_dlon(lam2 - lam1)
    east_gap_now = R_earth_km * np.cos(phi_ref) * abs(dlam_pair)
    pad = max(200.0, 0.6 * east_gap_now)

    east_span = east_gap_now/2.0 + pad
    north_span = 1200.0

    ax_local.set_xlim(-east_span, east_span)
    ax_local.set_ylim(-north_span, north_span)

    # draw ENU grid
    for y in np.linspace(-north_span, north_span, 7):
        ln, = ax_local.plot([-east_span, east_span], [y, y], lw=0.5, color=grid_color)
        local_lat_lines.append(ln)
    for x in np.linspace(-east_span, east_span, 7):
        ln, = ax_local.plot([x, x], [-north_span, north_span], lw=0.5, color=grid_color)
        local_lon_lines.append(ln)

def init():
    # midpoint at initial time
    lam_mid = lon_midpoint(lam1, lam2)
    phi_mid = 0.5*(phi1_0 + phi2_0)
    draw_local_grid(phi_mid, lam_mid, phi1_0, phi2_0)
    sep_text.set_text("")
    return [friend1_pt, friend2_pt, ant_line1, ant_line2, ant_f1, ant_f2, ant_pole, sep_text] + local_lat_lines + local_lon_lines

def update(frame):
    s = ease_in_out(frame/(n_frames-1))
    # advance each friend’s latitude independently toward the pole
    phi1 = phi1_0 + s*(phi_end - phi1_0)
    phi2 = phi2_0 + s*(phi_end - phi2_0)

    # ---- LEFT (globe)
    p1 = sph_to_cart(phi1, lam1)
    p2 = sph_to_cart(phi2, lam2)
    friend1_pt.set_data_3d([p1[0]], [p1[1]], [p1[2]])
    friend2_pt.set_data_3d([p2[0]], [p2[1]], [p2[2]])

    # ---- RIGHT (local ENU centered at midpoint in both lat & lon)
    lam_mid = lon_midpoint(lam1, lam2)
    if lock_camera_to_midpoint:
      # Rotate camera so the midpoint meridian faces the viewer.
      # mplot3d azim is degrees around z-axis. This puts lam_mid at the center/front.
      azim_deg = np.degrees(lam_mid) - 30.0
      ax_globe.view_init(elev=22, azim=azim_deg)
    phi_mid = 0.5*(phi1 + phi2)
    draw_local_grid(phi_mid, lam_mid, phi1, phi2)

    # meridian segments near the midpoint latitude
    phi_seg = np.linspace(phi_mid - 25*deg, min(phi_mid + 65*deg, 90*deg), 300)
    x1, y1 = enu_from_latlon(phi_mid, lam_mid, phi_seg, np.full_like(phi_seg, lam1))
    x2, y2 = enu_from_latlon(phi_mid, lam_mid, phi_seg, np.full_like(phi_seg, lam2))
    ant_line1.set_data(x1, y1)
    ant_line2.set_data(x2, y2)

    # current positions in ENU
    xf1, yf1 = enu_from_latlon(phi_mid, lam_mid, np.array([phi1]), np.array([lam1]))
    xf2, yf2 = enu_from_latlon(phi_mid, lam_mid, np.array([phi2]), np.array([lam2]))
    ant_f1.set_data(xf1, yf1)
    ant_f2.set_data(xf2, yf2)

    # pole direction in ENU
    xp, yp = enu_from_latlon(phi_mid, lam_mid, np.array([90*deg]), np.array([lam_mid]))
    ant_pole.set_data(xp, yp)

    # exact east–west separation (km) from ENU coordinates
    sep_east_km = float(abs(xf2 - xf1))
    sep_text.set_text(f"East–west separation: {sep_east_km:.0f} km")

    return [friend1_pt, friend2_pt, ant_line1, ant_line2, ant_f1, ant_f2, ant_pole, sep_text] + local_lat_lines + local_lon_lines

anim = FuncAnimation(fig, update, frames=n_frames, init_func=init, interval=1000/fps, blit=False)

# Export if desired:
if save_gif: anim.save("chicago_rome_meet_at_pole.gif", dpi=120, writer=PillowWriter(fps=fps))
# if save_mp4: anim.save("chicago_rome_meet_at_pole.mp4", dpi=150, fps=fps)  # requires ffmpeg

# plt.tight_layout()
plt.subplots_adjust(left=0.05, right=0.95, wspace=0.35)
plt.show()
