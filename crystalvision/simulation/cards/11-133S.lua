-- Cait Sith (11-133S): When Cait Sith enters the field, your opponent reveals
-- their hand. You may select 1 card in their hand other than a Backup. If you
-- do so, remove it from the game and your opponent draws 1 card.
return {
    on_enter = function(ctx)
        ctx:look_at_hand("opponent")
        local cards = ctx:select_cards({
            zone = "hand", scope = "opponent", up_to = true,
            any_of = { { kind = "Forward" }, { kind = "Monster" }, { kind = "Summon" } },
        })
        if not cards[1] then return end
        ctx:remove_card_from_game(cards[1])
        ctx:draw_cards("opponent", 1)
    end,
}
