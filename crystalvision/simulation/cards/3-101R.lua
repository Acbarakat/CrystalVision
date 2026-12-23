-- Enuo (3-101R): If a Character is put from the field into the Break Zone,
-- you may remove it from the game instead.
-- 《1》: Choose 1 card in the Break Zone. Remove it from the game.
return {
    replace_break_zone_with_removal = true,
    activated = {
        cp_cost = { "any" },
        condition = function(ctx) return ctx:has_card({ zone = "break_zone", scope = "all" }) end,
        on_resolve = function(ctx)
            local cards = ctx:select_cards({ zone = "break_zone", scope = "all" })
            if cards[1] then ctx:remove_card_from_game(cards[1]) end
        end,
    },
}
