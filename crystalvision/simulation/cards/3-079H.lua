-- Kefka (3-079H): If you control 3 or more different Element Backups, Kefka
-- gains +3000 power.
-- If you control 5 or more different Element Backups, Kefka gains Brave.
return {
    power_grants = {
        {
            amount = 3000,
            scale = "self",
            condition = { kind = "Backup", scope = "mine", distinct = "element", min = 3 },
        },
    },
    conditional_keywords = {
        {
            keyword = "Brave",
            condition = { kind = "Backup", scope = "mine", distinct = "element", min = 5 },
        },
    },
}
