-- Queen (3-151S): EX BURST When Queen enters the field, choose 1 Forward
-- opponent controls. If you control 2 or more [Job (Class Zero Cadet)]
-- Forwards, dull it. If you control 5 or more [Job (Class Zero Cadet)]
-- Forwards, break it instead.
local function queen(ctx)
    local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
    if not target then return end
    local cadets = ctx:count({ kind = "Forward", scope = "mine", job = "Class Zero Cadet" })
    if cadets >= 5 then
        target:destroy()
    elseif cadets >= 2 then
        target:dull()
    end
end
return { on_enter = queen, on_ex_burst = queen }
