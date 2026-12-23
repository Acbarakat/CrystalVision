-- Fusoya: When Fusoya enters the field, choose 1 Forward opponent controls.
-- Deal it 5000 damage. When Fusoya is put from the field into the Break Zone,
-- choose 1 Forward from your Break Zone. Add it to your hand.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:deal_damage(5000) end
    end,
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        ctx:return_card_from_break_zone({ type = "Forward" })
    end,
}
