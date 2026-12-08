return { keywords = { "Brave" }, activated = { dull_source = true, special_discard = true,
    on_resolve = function(ctx)
        local target = ctx:choose_forward()
        if not target then return end
        local removed = ctx:remove_top_card_from_game()
        if removed and removed.card_type == "Forward" then target:destroy() else target:deal_damage(3000) end
    end } }
