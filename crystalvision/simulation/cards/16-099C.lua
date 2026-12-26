-- Merald (16-099C): If you control 2 or more [Job (Morze's Soiree Member)],
-- Merald gains Haste.
-- When Merald enters the field, choose 1 Forward opponent controls. If you
-- control 4 or more [Job (Morze's Soiree Member)], break it.
local function members(minimum)
    return { scope = "mine", job = "Morze's Soiree Member", min = minimum }
end
return {
    conditional_keywords = { { keyword = "Haste", condition = members(2) } },
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target and ctx:condition(members(4)) then target:destroy() end
    end,
}
