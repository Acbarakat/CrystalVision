-- Ultima, the High Seraph (3-145L, Summon): If you control a Light Forward,
-- the cost to cast Ultima, The High Seraph is reduced by 2.
-- Remove from the game all the Forwards on the field other than Light and
-- Dark. Then, remove from the top of your deck twice the number of cards
-- removed by the previous effect.
return {
    cost_reduction = {
        amount = 2,
        condition = { kind = "Forward", scope = "mine", element = "Light", min = 1 },
    },
    on_play = function(ctx)
        local removed = 0
        local targets = ctx:all_matching({ kind = "Forward", scope = "all", exclude_element = { "Light", "Dark" } })
        for _, forward in ipairs(targets) do
            forward:remove_from_game()
            if not forward:is_on_field() then removed = removed + 1 end
        end
        for _ = 1, 2 * removed do
            if not ctx:remove_top_card_from_game() then break end
        end
    end,
}
