-- Nine (13-123L): You can dull 1 active Fire [Job (Class Zero Cadet)]Forward
-- and 1 active Lightning [Job (Class Zero Cadet)]Forward (instead of paying
-- the CP cost) to cast Nine.
-- When Nine enters the field or attacks, choose 1 Forward opponent controls.
-- Until the end of the turn, it loses 2000 power for each [Job (Class Zero
-- Cadet)] you control.
-- BLOCKED (not scripted): "You can dull 1 active Fire ... and 1 active Lightning
-- ... (instead of paying the CP cost) to cast Nine." (needs an alternative
-- casting cost)
local function weaken(ctx)
    local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
    if not target then return end
    local cadets = ctx:count({ scope = "mine", job = "Class Zero Cadet" })
    if cadets > 0 then target:gain_power(-2000 * cadets) end
end
return { on_enter = weaken, on_attack = weaken }
