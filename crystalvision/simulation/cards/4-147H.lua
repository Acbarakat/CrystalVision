-- Kefka (4-147H): EX BURST When Kefka enters the field, search for 1 Monster
-- and add it to your hand.
-- 《ダル》: Until the end of the turn, all the Monsters you control also become
-- Forwards with 7000 power.
local function find(ctx)
    local card = ctx:search({ kind = "Monster" })
    if card then ctx:add_to_hand(card) end
end

return {
    on_enter = find,
    on_ex_burst = find,
    activated = {
        dull_source = true,
        on_resolve = function(ctx)
            -- Only the Monsters on the field as it resolves (CR 11.12.4.2),
            -- including any that already became a Forward.
            for _, mine in ipairs(ctx:all_matching({ kind = "Character", scope = "mine", snapshot = true })) do
                if mine:card().card_type == "Monster" then mine:becomes_forward(7000, "end_of_turn") end
            end
        end,
    },
}
