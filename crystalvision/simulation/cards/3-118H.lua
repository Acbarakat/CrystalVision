-- Lightning (3-118H): EX BURST When Lightning enters the field, choose 1
-- [Card Name (Odin)] in your Break Zone. You may put it on top of your deck.
-- Gestalt Drive 《S》《雷》《1》《ダル》, discard 1 [Card Name (Odin)]: Choose up
-- to 2 Forwards of cost 4 or less. Break them.
local function odin_to_deck(ctx)
    local cards = ctx:select_cards({ zone = "break_zone", name = "Odin" })
    if cards[1] and ctx:may() then ctx:put_on_top_of_deck(cards[1]) end
end
return {
    on_enter = odin_to_deck,
    on_ex_burst = odin_to_deck,
    activated = {
        cp_cost = { "Lightning", "any" },
        dull_source = true,
        special_discard = true,
        discard_cost = "Odin",
        on_resolve = function(ctx)
            for _, target in ipairs(ctx:choose_targets({ kind = "Forward", max_cost = 4, count = 2, up_to = true })) do
                target:destroy()
            end
        end,
    },
}
