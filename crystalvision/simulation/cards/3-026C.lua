-- Kazusa (3-026C): When Kazusa enters the field, each player discards 1
-- card from his/her hand.
-- 《ダル》, put Kazusa into the Break Zone: Each player discards 1 card from
-- his/her hand.
local function each_discards(ctx)
    ctx:discard_from_hand("each", 1)
end
return {
    on_enter = each_discards,
    activated = {
        dull_source = true,
        discard_source = true,
        on_resolve = each_discards,
    },
}
