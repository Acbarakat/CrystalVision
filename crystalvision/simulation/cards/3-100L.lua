-- Exdeath (3-100L): When Exdeath attacks, all Characters opponent controls
-- lose their Jobs until the end of the turn.
-- Grand Cross 《S》《雷》《雷》《雷》《雷》《雷》《雷》《雷》: Remove all
-- Characters on the field other than Exdeath and all cards in the Break
-- Zone from the game.
return {
    on_attack = function(ctx)
        -- Only the Characters on the field when it triggered (CR 11.12.4.2).
        for _, character in ipairs(ctx:all_matching({ scope = "opponent", snapshot = true })) do
            character:grant_keyword("Loses Jobs")
        end
    end,
    activated = {
        cp_cost = { "Lightning", "Lightning", "Lightning", "Lightning", "Lightning", "Lightning", "Lightning" },
        special_discard = true,
        on_resolve = function(ctx)
            for _, character in ipairs(ctx:all_matching({ scope = "all", exclude_self = true })) do
                character:remove_from_game()
            end
            for _, card in ipairs(ctx:cards({ zone = "break_zone", scope = "all" })) do
                ctx:remove_card_from_game(card)
            end
        end,
    },
}
