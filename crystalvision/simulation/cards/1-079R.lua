-- Nora: EX BURST When Nora enters the field, you may search for 1
-- [Card Name (Hope)] and add it to your hand.
return {
    on_enter = function(ctx)
        ctx:search_card_name("Hope")
    end,
    on_ex_burst = function(ctx)
        ctx:search_card_name("Hope")
    end,
}
