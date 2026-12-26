-- Mog (VI) (19-125H): The cost required to cast Mog (VI) is reduced by 1 for
-- each [Category (VI)] Character you control.
-- When Mog (VI) attacks, all the Forwards you control gain First Strike until
-- the end of the turn.
-- Damage 3 -- When Mog (VI) enters the field, choose 1 Character. Dull it and
-- Freeze it. Draw 1 card.
-- BLOCKED (not scripted): "The cost required to cast Mog (VI) is reduced by 1
-- for each [Category (VI)] Character you control." (cost_reduction_per_category
-- counts Forwards only)
return {
    on_attack = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine", snapshot = true })) do
            forward:grant_keyword("First Strike")
        end
    end,
    on_enter = function(ctx)
        if ctx:controller_damage() < 3 then return end
        local target = ctx:choose_target({ kind = "Character" })
        if not target then return end
        target:dull()
        target:freeze()
        ctx:draw(1)
    end,
}
