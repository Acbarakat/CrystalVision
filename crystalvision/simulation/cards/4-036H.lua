-- Setzer (4-036H): When Setzer enters the field, you may search for 1
-- [Category (VI)] Character and add it to your hand.
-- When Setzer is put from the field into the Break Zone, choose 1 Forward
-- opponent controls. Dull it and Freeze it.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Character", category = "VI" })
        if card then ctx:add_to_hand(card) end
    end,
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then
            target:dull()
            target:freeze()
        end
    end,
}
