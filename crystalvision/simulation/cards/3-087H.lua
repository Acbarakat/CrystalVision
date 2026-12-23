-- Zeromus, the Condemner (3-087H, Summon): EX BURST Choose up to 1 Forward
-- from your Break Zone of cost equal to or less than the damage you have
-- been dealt. Return it to your hand. Your opponent selects 1 Forward of
-- cost equal to or less than the damage you have been dealt and puts it into
-- the Break Zone.
return {
    on_play = function(ctx)
        local damage = ctx:controller_damage()
        local cards = ctx:select_cards({
            zone = "break_zone", kind = "Forward", max_cost = damage, up_to = true,
        })
        if cards[1] then ctx:add_to_hand(cards[1]) end
        -- "Selects" any Forward on the field, not a choice (Game Research).
        local selected = ctx:select_target({
            kind = "Forward", scope = "all", max_cost = damage, chooser = "opponent",
        })
        if selected then selected:put_in_break_zone() end
    end,
}
