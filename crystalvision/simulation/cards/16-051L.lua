-- Cecil (16-051L): When Cecil enters the field, you may play 1 Character of
-- cost 4 or less from your hand onto the field. When it enters the field, if
-- it is a [Category (IV)] Character, choose up to 2 Backups. Activate them.
-- When 1 or more Characters you control are chosen by your opponent's Summons
-- or abilities, if your opponent doesn't pay 《2》, cancel their effects.
-- BLOCKED (not scripted): a choice of only Backups or Monsters does not trigger
-- the second ability (needs a once-per-declaration "Characters chosen" event).
return {
    on_enter = function(ctx)
        local played = ctx:play_from_hand_spec({ kind = "Character", max_cost = 4, optional = true })
        if not played or ctx:count_cards({ played:card() }, { category = "IV" }) == 0 then return end
        for _, backup in ipairs(ctx:choose_targets({ kind = "Backup", count = 2, up_to = true })) do
            backup:activate()
        end
    end,
    on_forwards_chosen_by_opponent = function(ctx)
        if not ctx:may_pay({ "any", "any" }, "opponent") then ctx:cancel_chooser_effect() end
    end,
}
