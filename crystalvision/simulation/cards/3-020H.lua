-- Phoenix (3-020H, Summon): Choose up to 1 Forward of cost 2 or less in your
-- Break Zone. Play it onto the field. Deal 2000 damage to all the Forwards
-- opponent controls.
return {
    on_play = function(ctx)
        local cards = ctx:select_cards({ zone = "break_zone", kind = "Forward", max_cost = 2, up_to = true })
        if cards[1] then ctx:play_card(cards[1]) end
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
            forward:deal_damage(2000)
        end
    end,
}
