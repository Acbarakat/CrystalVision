-- Edgar (17-002L): When Edgar enters the field, choose up to 2 [Category (VI)]
-- Forwards other than [Card Name (Edgar)] in your Break Zone. Add them to your
-- hand.
-- 《0》: Choose 1 [Category (VI)] Forward of cost 3 or more you control. The
-- next time you use its special ability this turn, you can do so without
-- paying 《S》. You can only use this ability during your turn and only once per
-- turn.
-- BLOCKED (not scripted): "《0》: ... use its special ability ... without
-- paying 《S》." (needs a waiver of the Special discard only;
-- gain_special_abilities_of(.., free_once) waives every cost)
return {
    on_enter = function(ctx)
        local cards = ctx:select_cards({
            kind = "Forward", category = "VI", exclude_name = "Edgar",
            count = 2, up_to = true,
        })
        for _, card in ipairs(cards) do ctx:add_to_hand(card) end
    end,
}
