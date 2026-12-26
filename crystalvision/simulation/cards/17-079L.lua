-- Shadow Lord (17-079L): When Shadow Lord enters the field, name 1 Job. Break
-- all the Forwards with named Job and [Job (Standard Unit)]. When 3 or more
-- Forwards are put from the field into the Break Zone by this effect, Shadow
-- Lord deals you 1 point of damage.
-- Damage 5 -- Shadow Lord gains +1000 power and Brave. Shadow Lord's Element
-- becomes Dark.
-- BLOCKED (not scripted): Damage 5 "Shadow Lord's Element becomes Dark."
-- (needs a conditional static Element change)
local HURT = { min_damage = 5 }
return {
    power_grants = { { amount = 1000, scale = "self", condition = HURT } },
    conditional_keywords = { { keyword = "Brave", condition = HURT } },
    on_enter = function(ctx)
        local job = ctx:name_job()
        local buried = 0
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", job = { job, "Standard Unit" } })) do
            if forward:destroy() and forward:in_break_zone() then buried = buried + 1 end
        end
        if buried >= 3 then ctx:damage_player("mine", 1) end
    end,
}
